# THM-F1 — Iterated RMS-normalised blocks: stability and extrapolation laws, minimax multi-depth supervision weights, and KL-regularised halting

**Problem:** F1 (Track F), `PROBLEMS.md`. **Coordinator:** `math-swarm-3-stochastic-dynamical`.
**Machine verification:** `verify/test_thm_f1_contractivity_extrapolation_halting.py`.
**Complexity tables (JSON):** `benchmarks/f1_extrapolation/complexity.json`.

This summary states what is proven, what was corrected or refuted, and what is still open. Part A (dynamics, adjoints,
halting), Part B (minimax supervision weights) and Part C (floating point) contain the full statements and proofs. Test
names cited inside the parts are unchanged in the merged verification file; file paths inside the parts refer to the
working copies under `scratch/coord-3/`.

Models. `Pi(x) = sqrt(d) x/|x|`. *Post-norm:* `u_{l+1} = Pi(u_l + F(u_l))` on the sphere `|u| = sqrt(d)`.
*Pre-norm:* `x_{l+1} = x_l + f(Pi(x_l))`, with loss and gates reading `Pi(x_l)`. The block is applied `P_train` times in
training and `P_eval = P_train + k` times at evaluation.

## S.1 Answer to the problem as posed

PROBLEMS.md asks (1) for necessary and sufficient spectral conditions under which extrapolation to `P_eval > P_train`
converges or diverges when only the terminal loss is trained, and (2) for optimal multi-depth supervision weights and a
KL halting regulariser that "guarantee a strict discrete Lyapunov function and monotone accuracy improvement".

1. **Terminal-only training constrains nothing beyond depth `P_train`.** Zero terminal loss is compatible with any prescribed
   later orbit and any Jacobian (Part A, Prop A4.2–A4.3), and the worst-case extrapolation error over `Lambda`-Lipschitz maps
   is infinite for every `Lambda > 0`; an a-priori bound on the initial distance does not help for `Lambda >= 1` unless
   `P_train` divides `k` (Part B, Thm B6). Zero loss at two consecutive depths forces the target to be a fixed point but not
   a stable one (Prop A4.4). So there is no spectral condition "under terminal-only training"; the spectral conditions below
   are conditions at a fixed point, which terminal-only training does not provide.
2. **Spectral conditions at a fixed point.**
   * *Post-norm* (Part A, Thm A2). Fixed points are exactly `F(u*) = c u*`, `c > -1`. With `J_T` the tangent compression of
     `DF(u*)` and `M = (I + J_T)/(1 + c)`: locally exponentially stable if every eigenvalue satisfies `|1 + mu| < 1 + c`,
     unstable if some `|1 + mu| > 1 + c`, undecided on the boundary (explicit pair of examples). Radial gain `c > 0` enlarges
     the stability disk; with `J_T = 0` the rate is exactly `1/(1 + c)`.
   * *Finite depth.* The first-order worst-case error gain over `k` extra loops is `‖M^k‖_2`, not `rho(M)^k`. With
     `rho(M) = 0.79` a generic tanh block has gains 1.10, 1.14, 0.99 at `k = 1, 3, 5`: no improvement at all at
     `P_eval in {4, 6, 8}` from `P_train = 3`. A shear example with `rho(M) = 1/2` has gains 10.02, 7.50, 3.13.
   * *Pre-norm* (Thm A3.2–A3.4). On an invariant ray `f(u*) = c u*`, `c > 0`, the residual radius grows linearly and each
     tangent mode is multiplied by `(rho_l + mu)/(rho_l + c)` at step `l`; the product is an exact Gamma-function ratio and
     behaves like `P^(Re mu / c - 1)`. Convergence is **algebraic**, and as `P -> infinity` the direction converges iff
     `Re mu < c` for all tangent eigenvalues (a half-plane, not a disk). At finite depth step `l` contracts a mode iff
     `|rho_l + mu| < rho_l + c`; a mode with `Re mu < c` can first be amplified enormously. `c = 0` is geometric with multiplier
     `1 + mu/rho_0`; for `c < 0` the radius shrinks linearly, ending in a finite-time singularity or a sign-alternating 2-cycle.
3. **Optimal supervision weights exist in a precise minimax sense, and they are not the last two depths.** For
   `Lambda`-Lipschitz maps on a Hilbert space with weighted training loss `sum_l w_l d_l^2 <= eps^2` (`d_l` = distance of
   iterate `l` to the target), let `E_k(w)` be the worst-case distance at depth `P + k`.
   * *Design duality* (Part B, Thm B0): `min_w E_k(w)^2 = eps^2 sup{ d_{P+k}^2 : d_l <= 1 for all supervised l }`, the optimal
     weights are the normalised multipliers of the constraints `d_l <= 1`, and the joint problem is a single SDP.
   * *Two depths* (Thm B1): `d_{P+k} <= a d_P + b d_{P-1}`, `a = sum_{j=0}^k Lambda^j`, `b = a - 1`, tight; optimal split
     `w_P : w_{P-1} = a : b`, value `eps (a + b)`.
   * *Three depths strictly beat two for every `Lambda > 0`* (Thm B5, Cor B3): for `k = 1` the optimum is
     `eps sqrt(1 + 4 Lambda^2)` with `w proportional to (Lambda^2, Lambda^2, 1 + 2 Lambda^2)`; closed forms for all `k` with an
     explicit dual certificate. For `P_train = 3` this is the global optimum.
   * When `(P-1)` divides `k` the optimum supervises only the first and last depth (Thm B4); such sparse weights have
     infinite worst case at other `k` when `Lambda >= 1` (Prop B7). A design robust over several `k` is again one SDP.
   * For `P >= 4` outside the commensurate case only proven two-sided bounds and numerical SDP optima are available.
4. **No weighting of finitely many visited depths can by itself guarantee a Lyapunov function.** Enforcing the decrease at
   the visited training iterates does not imply it at later iterates (Prop A5.2). What is proven instead:
   * an *a-posteriori certificate* (Thm A5.3): if `h = 2 L s/(1 - m)^2 < 1` at the last training iterate (`s` the last step
     length, `m` a contraction estimate there, `L` a Lipschitz bound on `DPhi`), there is a forward-invariant cap containing a
     unique fixed point and a strict Lyapunov function with `gamma = q^2`, `q = 1 - (1 - m) sqrt(1 - h)`;
   * for contractions, deep supervision drives the worst case to the training error geometrically in `P` (Thm B4(5)).
5. **Halting with a KL prior** (Part A, Thm A6.1–A6.7). For per-depth losses `ell_l` and a truncated geometric prior `p0`
   with hazard `lam0`, the objective `sum_l q_l ell_l + beta KL(q || p0)` has the unique minimiser
   `q*_l = p0(l) e^(-ell_l/beta)/Z`; the optimal hazards obey the backward "soft Snell" recursion
   `W_l = -beta log(lam0 e^(-ell_l/beta) + (1 - lam0) e^(-W_{l+1}/beta))`,
   `logit(lam*_l) = logit(lam0) + (W_{l+1} - ell_l)/beta`; and `dW_1/d ell_l = q*_l` exactly, so the regulariser *induces* the
   multi-depth supervision weights `q*`. `beta -> 0` gives hard optimal stopping, `beta -> infinity` gives `p0`. The mismatch
   between the horizon-`P` gate and the infinite-horizon gate is bounded explicitly (Thm A6.6), and under a Lyapunov decrease
   `V(Phi(u)) <= gamma V(u)` with per-step cost `tau` the optimal stopping depth is
   `n* = ceil(log(V_0 (1 - gamma)/tau)/log(1/gamma))` (Thm A6.7).

## S.2 Status of every claim

| Claim | Status | Where |
|---|---|---|
| Exact reverse-mode adjoints, post-norm and pre-norm (lead's "same for pre-norm" **corrected**) | proven; vs complex step `<= 7e-15` | A §2 |
| Post-norm fixed points, tangent map, hyperbolic dichotomy, disk | proven | A §3 |
| Extrapolation error law `rho(M)^k` | **refuted at finite depth**; `‖M^k‖_2` law proven | A §3(g) |
| Pre-norm Gamma product, power law, nonlinear dichotomy off the boundary | proven | A §4 |
| Marginal cases `rho(M) = 1`, `Re mu = c` | **open** (not decided by linearisation; examples both ways) | A §3(e), §4 |
| Terminal-only non-identifiability; two-depth fixed-point claim; truncated vs implicit gradient | proven (lead's rotation family **corrected**) | A §5 |
| Lyapunov statement, a-posteriori certificate | proven | A §6 |
| Gibbs law, soft Snell recursion, hazards, exact adjoint, limits, horizon mismatch, stopping depth | proven | A §7 |
| Soft Snell operator is a sup-norm contraction | **corrected**: not globally; modulus on a bounded interval, exactly `1 - lam0` in `Z = e^(-W/beta)` | A §7 |
| Kirszbraun reduction to a Gram SDP; design duality | proven | B §2 |
| Two-depth bound and optimal split | proven | B §3 |
| "Three or more depths help only for `Lambda < 1`" | **refuted**: strict gain for every `Lambda > 0` | B §4.3 |
| Global optimum for `P = 2`; `P = 3` all `k`; `(P-1) | k` all `P` | proven (primal instance + dual certificate) | B §4 |
| Global optimum for `P >= 4`, non-commensurate `k` | **numerical only**, inside proven brackets | B §4.4 |
| Terminal-only worst case with bounded initial distance | proven in the cases listed in Thm B6; otherwise proven bounds + numerical formula | B §5 |
| Unknown `Lambda` in an interval; heuristic weightings | proven (two-depth); heuristics table numerical | B §6 |
| Sphere with geodesic distance | rigorous remark only | B §7 |
| `(1,8,7)` error floor of the rounded iteration; soft Snell rounding | first-order bounds only | A §8, C |
| Matrix-free rigorous bound on `rho(M)` | **open** (power iteration gives an estimate, not a bound) | A §9–10 |

## S.3 Three-gate checklist

* **Gate 1 (proof).** Forward maps and exact reverse-mode cotangent recursions for both models and for the halting loss
  (Part A §2, Thm A6.3); stability, extrapolation and weight-design theorems with proofs (Parts A–B); rounding bounds
  (Part A §8, Part C).
* **Gate 2 (tests).** Adjoints against complex-step and Richardson finite differences (`< 1e-11`) and 80-digit mpmath;
  measured rates against `rho(M)`; Gamma products to `1e-12`; closed-form weights against SDP optima (SDP checks skip if no
  solver is installed, closed-form and certificate checks do not need one); `(1,8,7)` rounded iterations against the
  stated floors; adversarial cases (ill-conditioned weights `kappa` up to `1e8`, non-normal Jacobians, `c` near `-1`).
* **Gate 3 (complexity).** Part A §9: flops and bytes for a forward step, an adjoint step and a `k`-step power-iteration
  stability estimate at `d in {1024, ..., 32768}`, expected-depth savings from halting against the gate overhead with the
  no-regression guard at `d = 1024`. Part B §9: the weight-design SDP has Gram dimension `P + k`; closed-form weights cost `O(k)`.

## S.4 Prior art and what is new here

Sources opened by the literature scout this session are listed in `notes/coord-3/literature/LIT-E1-E2-F1.md`.

* Local attraction of looped-transformer fixed points via the spectral radius, and the role of normalisation Jacobians:
  Labovich (arXiv 2604.15259, Prop. 4). Strongly non-normal recurrence Jacobians at verified fixed points: Buehlmaier
  (arXiv 2607.10681), which is why the finite-depth `‖M^k‖` law matters here. Damped iterations with `Re lambda < 1`:
  Movahedi et al. (arXiv 2606.18206, Thm 3). Linear growth of the pre-norm residual: Loop-muP (arXiv 2606.18524, abstract only).
* "Overthinking" and progressive-loss training: Bansal et al. (arXiv 2202.05826), empirical. Halting with a KL-to-geometric
  prior: PonderNet (arXiv 2107.05407, eq. 3); the Gibbs form here is a corollary of that objective.
* Minimax analysis of fixed-point iterations for Lipschitz maps: Bravo, Cominetti and Lee (arXiv 2601.15996). SDP performance
  estimation for operator methods: Ryu, Taylor, Bergeling and Giselsson (arXiv 1812.00146, abstract only); the Kirszbraun
  interpolation step is proved directly in Part B rather than cited.
* Not found in any opened source: the closed stability disk in terms of the radial gain; the pre-norm Gamma-ratio law and
  nested-disk finite-depth criterion; the two-depth and three-depth extrapolation inequalities, the design duality and the
  resulting weights; the soft Snell recursion with its exact adjoint and horizon-mismatch bound.

## S.5 Refuted claims (see `kills/`)

* `KILL-F1-terminal-only-fixed-point.md` — zero terminal loss at depth 3 bounds the error at depths 4, 6, 8; zero loss at two
  consecutive depths implies a stable fixed point.
* `KILL-F1-prenorm-disk.md` — the pre-norm iteration has the post-norm stability disk and a geometric rate.
* `KILL-F1-multi-depth-no-gain-expansive.md` — supervising three depths cannot beat the best two-depth weighting when `Lambda >= 1`.
* Lead's own conjectures corrected inside Parts A–B: the `rho(M)^k` extrapolation law, the pre-norm adjoint, the rotation
  family, the sup-norm contraction of the soft Snell operator, and "a bound on the initial distance rescues terminal-only
  supervision".


## S.6 Gate 4 — drop-in implementation `impl/f1_contractivity_extrapolation_halting.py`

248 lines, numpy only, added after the charter update (Gate 4). Every function is tested against an independent naive
binary64 oracle in the merged verification file (part `f1impl`, 68 tests).

| function | theorem | oracle check |
|---|---|---|
| `soft_snell(ell, beta, a0)`: `W`, optimal hazard logits, Gibbs law `q*` (softmin form on `ell - min ell`) | A6.1–A6.3, C Thm 9.2 | Gibbs closed form 6.9e-15; brute-force simplex enumeration |
| `halting_loss(a, ell, beta, a0)`: loss, `dL/d ell = q`, exact gate-logit gradient | A6.3(b) | complex step 4.0e-15, `beta` from 1e-8 to 16 |
| `survival`, `hazards_to_q`, `kl_hazard` (sigma(-a) product / softplus log / hazard-form KL) | C §3 | naive forms asserted to fail (S = 0, NaN) |
| `halting_cost(q, C_F, C_g)` returning `(C_halt, use_gate)` | A §9 | guard turns the gate off in the `r = 1` worst case |
| `two_depth_weights`, `three_depth_weights` (cancellation-free, any `k`), `commensurate_weights`, `supervision_weights`, `ROBUST_W` | B1, B5, B4, §4.6 | B5 certificate identity exact in `Fraction` and SymPy; one SDP re-solve of `ROBUST_W` (1.0973 vs 1.0972) |
| `rms_normalize(x, fmt)`: exact power-of-two prescale, pairwise sum, `f64`/`f32`/`f187` engine | C Thm 7.1 | componentwise err/bound 0.91–0.97 (engine) |
| `postnorm_forward/vjp`, `prenorm_forward/vjp` for a block given as callables | A1 | complex step, 1.5e-16 relative, `d` in {7, 777, 1023}, `kappa(W1)` up to 1e8 |
| `power_rho`: `rho(M)` estimate and a rigorous lower bound on `||M^k||_2` | A2(g) | explicit matrices |
| `lyapunov_certificate(m, s, L)`: cancellation-free `r_-`, `q` | A5.3 | textbook `r_-` asserted to lose digits |

(1,8,7) parity: engine `Pi` relative L2 error at most 0.71 `u7` (bound 2.05 `u7`); binary32 halting on (1,8,7) losses within
Thm 9.2 plus a recentring term `2u(Delta + max|ell|)` (err/bound at most 0.28; that extra term is first-order accounting by the implementer and is not covered by Thm 9.2); weight rounding costs at most a factor `1 + 2.1 u7` in the certified worst case. The VJP
on (1,8,7) state tapes is **measured** at no more than 10.7 `u7` and asserted against a `4 P u7` envelope; there is no
proof (A §8 GAP).

**Copy-paste defaults.** Run the halting recursion in binary32 even with (1,8,7) states. Use the gate only if
`C_halt < P C_F` (zero regression at `N = 1024` by construction). Supervision weights: the closed forms for known `k`,
`ROBUST_W` (numerical) for unknown `k`, and never first-and-last-only weights when `k` is not fixed. The cost table
(`N = d` in {1024, ..., 32768}) reproduces Part A Table T9.1 exactly (24.9 % saving at `N = 1024`); it is also in
`benchmarks/f1_extrapolation/complexity.json`.

---


# Part A — Dynamics, adjoints, extrapolation and halting

*Merged from `scratch/coord-3/f1-dynamics/PART_A.md`.*

## F1 Part A — Spectral stability, extrapolation, exact adjoints and halting recursion for iterated RMS-normalised blocks

Coordinator `math-swarm-3-stochastic-dynamical`, Track F, problem F1 (Part A). Status: scratch deliverable, not registered.
Machine verification: `test_f1_dynamics.py` (36 tests, about 3 s, deterministic). Every number quoted below is produced by
`explore_tables.py` (captured in `tables_output.txt`) or by a named test.

Legend: **PROVEN** = complete proof in this file, with the statement also checked symbolically or numerically by the tests
(a test is evidence, not the proof); **CORRECTED** = the lead's conjecture was false or incomplete as stated and the
corrected statement is proven; **GAP** = a step that is not proven here.

### 0. Verdicts

| Target | Verdict | What changed relative to the conjecture |
|---|---|---|
| S1 | PROVEN (post-norm); CORRECTED (pre-norm) | "Same for pre-norm" is false: the pre-norm propagator is `I + DPi(x_l) J_l^T`, not `(I + J_l)^T DPi`, and its parameter cotangent carries no `DPi` factor. The pre-norm map is not scale invariant in `x_0`. |
| S2 | PROVEN (fixed points, `M`, hyperbolic dichotomy, disk, rate `1/(1+c)`); CORRECTED (error law) | `e_{P_eval} ~ rho(M)^(P_eval-P_train) e_{P_train}` is false at finite depth. The first-order worst-case gain is `‖M^k‖_2`, which exceeds 1 for `k = 1, 3` on a generic tanh block with `rho(M) = 0.79`, and equals 10.02, 7.50, 3.13 on a shear example with `rho(M) = 1/2`. |
| S3 | PROVEN (Gamma product, power law, nonlinear dichotomy off the boundary, `c = 0`, `c < 0`); CORRECTED emphasis | The half-plane `Re mu < c` is only the `P -> infinity` criterion. At finite depth step `l` contracts a mode iff `mu` lies in the disk `abs(rho_l + mu) < rho_l + c`; a mode with `Re mu < c` can be amplified by `7e20` before it decays. Marginal case `Re mu = c`: not decided by linearisation (explicit pair of examples). |
| S4 | CORRECTED (rotation family); PROVEN (rest) | The rotation family reaches exactly `P/gcd(k,P)` angular errors at depth `P+k`, not any error. An explicit affine (non-normal linear) family reaches every error in `(0, pi/2)`; bump interpolation prescribes any later orbit and any Jacobian. Two-depth claim, unstable example and truncation identity proven. |
| S5 | PROVEN, plus a new a-posteriori certificate | Kantorovich-type condition `2 L s < (1-m)^2` at the last training iterate gives a forward-invariant cap, a unique fixed point and a strict Lyapunov function with `gamma = q^2`. |
| S6 | PROVEN (Gibbs law, recursion, hazards, adjoint, limits, logit gradient, horizon mismatch, stopping depth); CORRECTED (contraction) | The operator is not a sup-norm contraction on all bounded functions. It has modulus `kappa = (1-lam0)/((1-lam0) + lam0 e^{-Delta/beta})` on a bounded invariant order interval and is exactly affine with modulus `1-lam0` in the coordinate `Z = e^{-W/beta}`. |

Open items are collected in section 10.

### 1. Setting, notation, assumptions

* `d >= 2`, `|.|` Euclidean norm, sphere `S = {u : |u| = sqrt(d)}`, `Pi(y) = sqrt(d) y/|y|` on `R^d \ {0}`.
* `P_u = I - u u^T/d` is the orthogonal projector onto `T_u S = u-perp` for `u in S`. At a distinguished point `u*`:
  `P_perp = P_{u*}`, `T = u*-perp`, `B in R^{d x (d-1)}` an orthonormal basis of `T`, `J_T = B^T J B` (tangent compression).
* Post-norm: `u_{l+1} = Phi(u_l) = Pi(y_l)`, `y_l = u_l + F(u_l)`. Pre-norm: `x_{l+1} = x_l + f(Pi(x_l))`, reads `u_l = Pi(x_l)`.
* Gates `lam_l = sigmoid(a_l)`, `a_l = <w, u_l> + b` for `l < P`, `lam_P = 1`; `S_l = prod_{j<=l}(1 - lam_j)`; `q_l = lam_l S_{l-1}`.
* (A1) `F, f` are `C^2` on a neighbourhood of `S`. (A2) no zero crossing: `y_l != 0`, `x_l != 0` on the trajectories considered.
* Depth indexing: `u_0` (or `x_0`) is the input, losses and gates read depths `1..P`.

### 2. S1 — forward derivative and exact reverse-mode adjoints

**Lemma A1.0.** `DPi(y) = (sqrt(d)/|y|)(I - yhat yhat^T)`, `yhat = y/|y|`. It is symmetric, `DPi(y) y = 0`, `Pi(y)^T DPi(y) = 0`, and
`DPi(k u) = P_u / |k|` for `u in S`, `k != 0`.

*Proof.* `D|y| = yhat^T`, so `D(y/|y|) = I/|y| - y yhat^T/|y|^2`. The remaining claims are immediate. Checked symbolically
(`test_f1a_s1_dpi_symbolic`). ∎

**Theorem A1 (exact cotangent recursions).** Let `L = L(u_1, ..., u_P)` be any `C^1` function of the read states and let
`g_l = dL/du_l` denote its direct partial derivatives (`g_0 = 0`). Write `J_l = DF(u_l)` (resp. `Df(u_l)`).

(a) Post-norm. With `ubar_P = g_P`, for `l = P-1, ..., 0`:

    ybar_l   = DPi(y_l) ubar_{l+1}
    thetabar += (dF/dtheta (u_l))^T ybar_l
    ubar_l   = (I + J_l)^T ybar_l + g_l

and `ubar_0 = dL/du_0`. For terminal-only loss (`g_l = 0`, `l < P`) this is `ubar_l = (I + J_l)^T DPi(y_l) ubar_{l+1}`.

(b) Pre-norm. With `xbar_P = DPi(x_P) g_P`, for `l = P-1, ..., 0`:

    thetabar += (df/dtheta (u_l))^T xbar_{l+1}
    xbar_l   = xbar_{l+1} + DPi(x_l) [ J_l^T xbar_{l+1} + g_l ]

and `xbar_0 = dL/dx_0`.

(c) Halting loss `L = sum_l q_l ell_l(u_l) + beta KL(q || p0)` with a parametric gate. Then
`g_l = q_l grad ell_l(u_l) + abar_l w`, `wbar = sum_{l<P} abar_l u_l`, `bbar = sum_{l<P} abar_l`, and `abar_l` is given by Theorem A6.3.

*Proof.* (a) `du_{l+1} = DPi(y_l)(I + J_l) du_l + DPi(y_l) d_theta F(u_l)`. Transposing and using the symmetry of `DPi`
gives the recursion; the direct term `g_l` is added because `u_l` is also read by the loss. (b) `du_l = DPi(x_l) dx_l` and
`dx_{l+1} = (I + J_l DPi(x_l)) dx_l + d_theta f(u_l)`; the transpose of `I + J_l DPi(x_l)` is `I + DPi(x_l) J_l^T`, and the read
of `u_l` contributes `DPi(x_l) g_l`. (c) chain rule. ∎

For `F(u) = W2 tanh(W1 u)`: `h_l = tanh(W1 u_l)`, `v = (1 - h_l^2) * (W2^T z)`, `J_l^T z = W1^T v`, `W2bar += z h_l^T`,
`W1bar += v u_l^T`, where `z = ybar_l` (post-norm) or `z = xbar_{l+1}` (pre-norm).

**Corollary A1.1 (structure).**
1. Post-norm: `<y_l, ybar_l> = 0` — the cotangent of every pre-normalisation state is exactly tangential.
2. Pre-norm: `<x_l, xbar_l> = <x_l, xbar_{l+1}>` — the correction term is orthogonal to `x_l`, so the radial cotangent is
   transported unchanged through a step.
3. The pre-norm loss is not scale invariant in `x_0` (`<x_0, xbar_0> != 0` in general): the radius `rho_0 = |x_0|/sqrt(d)` is a
   genuine state variable (it sets the effective step size, Lemma A3.1).

**Corollary A1.2 (adjoint–spectrum duality).** At a post-norm fixed point `u*` (Theorem A2) with terminal cotangent `g`:
`ubar_0 = (A^T)^P g`, `A = P_perp (I + J)/(1+c)`. On a pre-norm invariant ray `x_l = (rho_0 + l c) u*` (Theorem A3.2):
`xbar_0 = B G_P^T B^T g / rho_0`, `G_P = prod_{l<P} (rho_l I + J_T)/(rho_l + c)`, and `<u*, xbar_0> = 0`.
So state gradients decay or explode geometrically (`rho(M)^P`) in the post-norm model and only polynomially
(`P^{Re mu/c - 1}`) in the pre-norm model with `c > 0`.

*Proof.* Post-norm: all `y_l = (1+c) u*`, so each step multiplies by `((I+J)^T P_perp/(1+c)) = A^T`. Pre-norm:
`DPi(x_l) = P_perp/rho_l`; in the splitting `R u* + T` the propagator `I + J P_perp/rho_l` is block triangular with tangent
block `(rho_l I + J_T)/rho_l` and fixes `u*`; `xbar_P = P_perp g/rho_P` and `prod_{l<P} (rho_l + c)/rho_l = rho_P/rho_0`. ∎

**Verification** (`test_f1a_s1_*`, `test_f1a_adversarial_edge_cases`; `d = 7`, `r = 5`, `P = 4`, all 85 inputs: state, `W1`, `W2`,
gate `w`, `b`, full halting loss):

| check | post-norm | pre-norm |
|---|---|---|
| max abs. error vs Richardson central difference (6th order, `h = 4e-4`) | 1.4e-11 | 1.7e-11 |
| max abs. error vs complex step (`h = 1e-30`) | 8.9e-16 | 1.0e-15 |
| ill-conditioned `kappa(W1) in {1, 1e4, 1e8}`: FD / complex step | <= 1.6e-11 / 2.4e-15 | <= 2.0e-11 / 7.1e-15 |
| 80-digit mpmath, central FD `h = 1e-25` (state, `W1`, `W2`) | 1.9e-49 | — |
| duality `ubar_0 = (A^T)^P g`, `xbar_0 = B G_P^T B^T g/rho_0`, `P in {1,3,8}` | < 1e-12 | < 1e-12 |

Note on the finite-difference reference: a plain 4th-order difference at `h = 1e-3` showed errors up to 4.8e-6 on stiff `W1`
entries although the complex-step error was 7e-15; the error scaled exactly as `h^4` (ratio 122 for `h -> 0.3 h`), i.e. it was
truncation of the reference, not an adjoint error. The test therefore uses a Richardson-extrapolated difference and keeps
the 1e-9 threshold.

### 3. S2 — post-norm stability

**Theorem A2.** Let `F` be `C^1` near `u* in S`.

(a) *Fixed points.* `Phi(u*) = u*` iff `F(u*) = c u*` for some `c > -1`. If `F(u*) = c u*` with `c < -1` then `Phi(u*) = -u*`;
`c = -1` is the singular case `y* = 0`.

(b) *Tangent map.* If `F(u*) = c u*`, `c != -1`, then `DPhi(u*) = P_perp (I + J)/|1 + c|`, `J = DF(u*)`. Its spectrum on `R^d` is
`{0}` together with the spectrum of its restriction to `T`. For `c > -1` the restriction is
`M = (I + J_T)/(1 + c)`, with eigenvalues `(1 + mu)/(1 + c)`, `mu in spec(J_T)`.

(c) *Stable side.* If `rho(M) < 1`, equivalently `|1 + mu| < 1 + c` for all `mu in spec(J_T)`, then `u*` is locally
exponentially stable: for every `eps > 0` there are a norm and a neighbourhood with `|Phi(u) - u*| <= (rho(M) + eps)|u - u*|`.

(d) *Unstable side.* If `rho(M) > 1` then `u*` is unstable (there is `r_0 > 0` and points arbitrarily close to `u*` whose
orbits leave the `r_0`-ball).

(e) *Boundary.* If `rho(M) = 1` the linearisation does not decide.

(f) *`c < -1`, odd `F`.* `{u*, -u*}` is a 2-cycle with `D(Phi^2)(u*)|_T = M^2`, `M = (I + J_T)/(1 + c)`. It is stable if
`|1 + mu| < |1 + c|` for all `mu` and unstable if some `|1 + mu| > |1 + c|`. For non-odd `F` nothing follows without `F(-u*)`.

(g) *Finite-depth law (corrects the conjecture).* For `F in C^2`, `e = B^T(u - u*)` and fixed `k`:
`B^T(Phi^k(u) - u*) = M^k e + O(|e|^2)`. Hence, to first order, over all perturbations of a given size at depth `P_train`,

    sigma_min(M^k) |e_P|  <=  |e_{P+k}|  <=  ‖M^k‖_2 |e_P| ,   k = P_eval - P_train ,

both bounds are attained, and `‖M^k‖_2 >= rho(M)^k` with equality for all `k` when `M` is normal (e.g. `J_T` symmetric).
`rho(M)^k` is only the asymptotic rate, `lim_k ‖M^k‖^{1/k} = rho(M)`; if `M = V Lambda V^{-1}` then
`‖M^k‖_2 <= kappa(V) rho(M)^k`, so decay is guaranteed only for `k > log kappa(V)/log(1/rho(M))`.

*Proof.* (a) `Pi(u + F(u)) = u` with `|u| = sqrt(d)` iff `u + F(u) = k u`, `k > 0`. (b) Chain rule and Lemma A1.0 with
`y* = (1+c) u*`: `DPi(y*) = P_perp/|1+c|`. For the spectrum, `P_perp X` and `P_perp X P_perp` have the same non-zero
eigenvalues. (c) In the orthographic chart `z = B^T u` the map has derivative `M` at 0; choose a norm with
`‖M‖ <= rho + eps/2` and shrink the neighbourhood so the `C^1` remainder is at most `(eps/2)|z|` (Ostrowski).

(d) Split `T = E_u + E_cs` into the generalised eigenspaces with `|lambda| > 1` and `|lambda| <= 1`; let
`a = min{|lambda| : |lambda| > 1}` and `0 < eta < (a-1)/4`. Choose norms with `|M x| >= (a - eta)|x|` on `E_u` and
`|M y| <= (1 + eta)|y|` on `E_cs`, and put `|(x,y)| = max(|x|,|y|)`. In the chart `G(z) = M z + R(z)` with
`|R(z)| <= eta |z|` for `|z| <= r_0`. On the cone `C = {|x| >= |y|}`: `|x'| >= (a - 2 eta)|x|` and
`|y'| <= (1 + 2 eta)|x| <= |x'|`. So `C` is invariant inside the ball and `|z'| >= (a - 2 eta)|z|` with `a - 2 eta > 1`:
every orbit starting in `C \ {0}` leaves the `r_0`-ball.

(e) `d = 2`, `F(u) = s (u_2/sqrt 2)^3 R u`, `R` the quarter turn, `s = -1` or `+1`: `F(u*) = 0`, `DF(u*) = 0` at
`u* = (sqrt 2, 0)`, so `c = 0`, `M = 1` for both signs. The angle obeys `theta' = theta + s arctan(sin^3 theta)`:
`s = -1` converges like `theta_l ~ (2 l + theta_0^{-2})^{-1/2}` (algebraic), `s = +1` escapes.

(f) For odd `F`, `DF(-u*) = J` and `y(-u*) = |1+c| u*`, so both factors of `D(Phi^2)(u*)` equal `P_perp (I+J)/|1+c|`;
apply (c), (d) to `Phi^2`. (g) Taylor expansion of the `k`-fold composition; the extremal ratios of a linear map are its
extreme singular values. ∎

**Consequences.** Radial gain `c > 0` enlarges the stability disk `{|1 + mu| < 1 + c}` (centre `-1`, radius `1 + c`).
With `J_T = 0` the rate is exactly `1/(1+c)`; for `F(u) = c u* <u*,u>/d` this is exact at every amplitude:
`tan(angle(u_{l+1}, u*)) = tan(angle(u_l, u*))/(1 + c)`. For linear `F(u) = A u` the iteration is the normalised power method
for `I + A` and the criterion reduces to dominance of the eigenvalue `1 + c`; in the gnomonic chart `t = (u_j/u_1)_{j>1}`
the recursion `t_{l+1} = M t_l` is exact at every amplitude.

**Table T2.1** — tanh block `F(u) = W2 tanh(W1 u)` with planted `F(u*) = c u*` (seed 0). "measured" is a trajectory-only
least-squares AR(2) fit on 16 consecutive error vectors of the nonlinear iteration (binary64).

| d | case | c | max abs(1+mu) | 1+c | rho(M) | measured | rel. diff | ‖M^k‖_2, k = 1, 3, 5 | rho^k, k = 1, 3, 5 |
|---|---|---|---|---|---|---|---|---|---|
| 6 | stable | 0.8 | 1.334738 | 1.8 | 0.7415212941 | 0.7415187401 | 3.4e-6 | 0.804, 0.503, 0.304 | 0.742, 0.408, 0.224 |
| 6 | unstable | 0.1 | 1.601662 | 1.1 | 1.4560559930 | 1.4560560368 | 3.0e-8 | 1.663, 4.108, 9.882 | 1.456, 3.087, 6.545 |
| 12 | stable | 0.8 | 1.421087 | 1.8 | 0.7894930164 | 0.7894942123 | 1.5e-6 | **1.103, 1.145, 0.986** | 0.789, 0.492, 0.307 |
| 12 | unstable | 0.1 | 1.751928 | 1.1 | 1.5926619726 | 1.5926619413 | 2.0e-8 | 2.575, 11.98, 42.21 | 1.593, 4.040, 10.25 |

At 80 digits (`d = 5`, 2-pole Prony fit on a scalar probe after 150 steps): stable `rho(M) = 0.72128733567306880786`, fitted
`0.72128733567306880382` (relative difference 5.6e-18); unstable `1.4065391950919321844` vs `1.4065391950919322909` (7.6e-17).

**Table T2.2 — the `rho^k` law fails at the depths of interest.** `F(u) = A u`, `I + A = [[2,0,0],[0,1,20],[0,0,1]]`,
`u* = sqrt(3) e_1`, `M = [[1,20],[0,1]]/2`, `rho(M) = 1/2`. Exactly, `‖M^k‖_2 = 2^{-k}(a + sqrt(a^2+4))/2` with `a = 20k`.

| k = P_eval - 3 | rho^k | worst-case gain ‖M^k‖_2 (nonlinear iteration matches to 1e-5) |
|---|---|---|
| 1 | 0.5 | 10.024938 |
| 3 | 0.125 | 7.502083 |
| 5 | 0.03125 | 3.125312 |
| 20 | 9.5e-7 | 3.8e-4 |

The third row of T2.1 shows the same effect on an unstructured tanh block: with `rho(M) = 0.79` the worst-case error does
not shrink at all between `P_train = 3` and `P_eval in {4, 6, 8}`.

### 4. S3 — pre-norm stability (algebraic, not geometric)

Write `x = rho u`, `rho = |x|/sqrt(d) > 0`, `u in S`; `alpha(u) = <u, f(u)>/d`; `f_T(u) = P_u f(u)`.

**Lemma A3.1 (exact projected-Euler form).** If `rho + alpha(u) > 0` then one pre-norm step is

    u'   = Pi( u + h f_T(u) ),   h = 1/(rho + alpha(u)),
    rho' = sqrt( (rho + alpha(u))^2 + |f_T(u)|^2/d ).

*Proof.* `x' = rho u + alpha u + f_T = (rho + alpha)(u + h f_T)` and `|u + h f_T|^2 = d + h^2 |f_T|^2` because `f_T ⟂ u`. ∎

So the pre-norm model is the post-norm model for the tangent field `f_T` with a state-dependent step `h_l = 1/(rho_l + alpha_l)`.
With `alpha ≈ c > 0` the steps are harmonic, `h_l ≈ 1/(rho_0 + (l+1)c)`: `sum h_l = infinity`, `sum h_l^2 < infinity`. Early steps
behave like a discrete map (disk criterion), late steps like the flow `u' = P_u f(u)` (half-plane criterion).

**Theorem A3.2 (first-order law and Gamma product).** Let `f in C^2`, `f(u*) = c u*`, `rho_l := rho_0 + l c > 0` for `l <= P`.
The ray `x_l = rho_l u*` is invariant. For `x_0 = rho_0 Pi(u* + B delta_0)` and `delta_l := B^T Pi(x_l)`:

    delta_{l+1} = (rho_l I + J_T) delta_l /(rho_l + c) + O(|delta_l|^2),      |x_l|/sqrt(d) = rho_l + O(|delta_0|),
    delta_P = G_P delta_0 + O(|delta_0|^2),   G_P = prod_{l=0}^{P-1} (rho_l I + J_T)/(rho_l + c)   (commuting factors).

For `c != 0`, on an eigenvalue `mu` of `J_T`, with `a = (rho_0 + mu)/c`, `b = (rho_0 + c)/c`:

    g_P(mu) = prod_{l<P} (rho_l + mu)/(rho_l + c) = (a)_P/(b)_P = Gamma(a+P) Gamma(b) / (Gamma(a) Gamma(b+P)),

(use the Pochhammer form when `a` is a non-positive integer: then `rho_l + mu = 0` for some `l` and the mode is annihilated
exactly — "deadbeat"). For `c > 0`: `g_P(mu) = (Gamma(b)/Gamma(a)) P^{mu/c - 1} (1 + O(1/P))`, hence
`|g_P(mu)| ≍ P^{Re mu/c - 1}`; a Jordan block of size `m` contributes `P^{Re mu/c - 1} (log P)^{m-1}`.

*Extrapolation gain law.* `G(P1 -> P2) = prod_{l=P1}^{P2-1} (rho_l I + J_T)/(rho_l + c)`, modal value
`Gamma(a+P2) Gamma(b+P1) / (Gamma(a+P1) Gamma(b+P2))`. In the units `kappa = rho_0/c`, `m = mu/c`:
`G = prod_{l=P1}^{P2-1} (kappa + l + m)/(kappa + l + 1)`.

*Proof.* `Pi(x_l) = u* + B delta_l + O(|delta_l|^2)`, `f(Pi(x_l)) = c u* + J B delta_l + O(|delta_l|^2)`, so
`x_{l+1} = (rho_l + c + O(delta)) u* + B(rho_l I + J_T) delta_l + O(|delta_l|^2)`; divide by the new radius. The product is a
ratio of rising factorials; the asymptotics is `Gamma(z+P)/Gamma(w+P) = P^{z-w}(1 + O(1/P))`; for Jordan blocks
`G_P = g_P(J_T)` and `d^j g_P/d mu^j = g_P * O((log P)^j)`. ∎

**Corollary A3.3 (finite depth: nested disks; refines "half-plane, not disk").** For `c > 0` the factor of step `l` has
modulus `< 1` iff `mu in D_l := {|rho_l + mu| < rho_l + c}` iff `rho_l > l*(mu) := (|mu|^2 - c^2)/(2(c - Re mu))`. The disks are
nested, internally tangent at `mu = c`, and `union_l D_l = {Re mu < c}`. Therefore:

* if `mu in D_{P_train}`, the modal gain `|G(P_train -> P_eval)|` is `< 1` and strictly decreasing in `P_eval`;
* if `mu` is outside the closure of `D_{P_eval - 1}`, the gain is `> 1` and increasing up to `P_eval`;
* in between, the gain first grows and decays only after `rho_l` passes `l*(mu)`.

Example (`rho_0 = c = 1`, `mu = -0.5 + 40i`, so `Re mu < c` and `l* = 533`): `|g_P| = 2.7e3, 1.9e7, 3.1e20, 7.1e20, 7.7e17, 7.7e14`
at `P = 3, 8, 100, 1e4, 1e6, 1e8`. For real `m = mu/c` the sensitivity is polynomial in depth:

    m >= 1 :                 1 <= G(P1 -> P2) <= ((kappa + P2)/(kappa + P1))^{m-1},
    -(kappa + P1) < m <= 1 : 0 <  G(P1 -> P2) <= ((kappa + P1 + 1)/(kappa + P2 + 1))^{1-m}.

*Proof.* `|rho + mu|^2 < (rho + c)^2` iff `|mu|^2 - c^2 < 2 rho (c - Re mu)`. Nestedness: `|mu + rho + c| <= |mu + rho| + c`. The two
bounds follow from `log(1+x) <= x` and comparison of `sum 1/(kappa + l + 1)` with `int dx/x`. ∎

**Theorem A3.4 (nonlinear dichotomy, `c > 0`).** Let `sigma_max = max Re spec(J_T)`.

(i) If `sigma_max < c`, the ray is locally attracting in direction: for every `rho_0 > 0` there is `eps > 0` such that
`|delta_0| < eps` implies `delta_l -> 0`, and then `|delta_l| = O(l^{sigma_max/c - 1 + eta})` for every `eta > 0`.

(ii) If `sigma_max > c`, the ray is unstable in direction.

(iii) If `sigma_max = c` the linearisation does not decide (Proposition A3.5).

*Proof.* By Lemma A3.1 and the expansion in A3.2, in the chart `delta = B^T u`:
`delta' = delta + h (B_0 delta + r(delta, h))`, `B_0 = J_T - c I`, `|r| <= K |delta|^2` for `|delta| <= eps_0`, `h <= h_0`, and
`rho' = rho + c + O(|delta|)`. While `|delta_j| <= eps`, `rho_0 + l(c - c_eps) <= rho_l <= rho_0 + l(c + c_eps)` with `c_eps -> 0`.

(i) `B_0` is Hurwitz with abscissa `-s`, `s = c - sigma_max`. Fix `0 < eta' < s/2` and an inner product with
`<z, B_0 z>_H <= -(s - eta')|z|_H^2`. Then `|delta + h B_0 delta|_H <= (1 - h(s - 1.5 eta'))|delta|_H` once `h ‖B_0‖_H^2 <= eta'`, and
the remainder adds at most `h (eta'/2)|delta|_H` when `|delta|_H <= eps_1`. Phase 1: for the finitely many steps `l < L_0`
before `h_l` is that small, the step map is `C^1` near the ray and fixes `delta = 0`, so `|delta_{l+1}| <= Lambda |delta_l|`;
take `|delta_0| <= eps_1 Lambda^{-L_0}`. Phase 2: `|delta_{l+1}|_H <= (1 - h_l (s - 2 eta'))|delta_l|_H`, and
`prod (1 - h_j (s - 2 eta')) <= exp(-(s - 2 eta') sum h_j) <= C l^{-(s - 2 eta')/(c + c_eps)}`. Since `delta_l -> 0`, the
argument can be restarted at a later depth with smaller `eps` and `eta'`, which gives every exponent above `sigma_max/c - 1`.

(ii) Split `T = E_u + E_cs` for `B_0` (`Re > 0` / `Re <= 0`), `a = min Re` on `E_u`, `0 < eta < a/6`, inner products with
`<x, B_0 x> >= (a - eta)|x|^2`, `<y, B_0 y> <= eta |y|^2`. For small `h` and `|delta| <= eps`, on the cone `{|x| >= |y|}`:
`|x'| >= (1 + h(a - 3 eta))|x|` and `|y'| <= (1 + 3 h eta)|x| <= |x'|`. The cone is invariant and
`|x_l| >= |x_{L_0}| prod (1 + h_j a/2)`, which diverges because `sum h_j = infinity` as long as the orbit stays in the
`eps`-ball; so it leaves. Initial points in the cone exist arbitrarily close to the ray: `G_{L_0}` is invertible on `E_u`
(its eigenvalues `(rho_l + mu)/(rho_l + c)` do not vanish for `Re mu > c > 0`). ∎

**Proposition A3.5 (marginal case).** `d = 2`, `f(u) = c u + s (u_2/sqrt 2)^3 R u`, `s = -1` or `+1`: `J_T = c` exactly for both
signs. By Lemma A3.1, `theta' = theta + arctan(h_l s sin^3 theta)`. For `s = -1`, `theta_l^{-2} ≈ theta_0^{-2} + 2 sum_{j<l} h_j`,
i.e. `theta_l ~ sqrt(c/(2 log l))` — convergence, but only like `1/sqrt(log P)`. For `s = +1` the direction escapes after
`sum h_j ≈ 1/(2 theta_0^2)`, i.e. after about `exp(c/(2 theta_0^2))` steps. With a complex marginal eigenvalue `mu = c + i omega` the
linear factor has constant modulus `|Gamma(b)/Gamma(a)|` in the limit and phase `(omega/c) log P` (log-periodic rotation).

**Proposition A3.6 (`c = 0`).** `{rho u*}` is a ray of fixed points and `delta_{l+1} = (I + J_T/rho_l) delta_l + O(|delta_l|^2)`,
`rho_{l+1} = rho_l + O(|delta_l|)`. If `rho(I + J_T/rho_0) < 1` the ray is attracting near `rho_0` with geometric rate
`rho(I + J_T/rho_inf)`, `rho_inf = rho_0 + O(|delta_0|)`; if it is `> 1` the ray is unstable there. The multiplier of a mode is
`1 + mu/rho_0`; it is `< 1` in modulus iff `Re mu < 0` and `rho_0 > |mu|^2/(2|Re mu|)`. Small state norm is destabilising.

*Proof.* Same chart computation with `alpha(u) = O(|delta|)`. Stable case: the condition is open in `rho`; in an adapted norm
`|delta_{l+1}| <= q |delta_l|`, `q < 1`, as long as `|rho_l - rho_0| <= r_1`, and the total radial drift is bounded by
`K sum |delta_l| <= K |delta_0|/(1-q)`. Unstable case: cone argument as in A2(d); before the orbit leaves the `eps`-ball
`sum |delta_j|` is dominated by a geometric series in its last term, so `rho` stays within `r_1`. ∎

**Proposition A3.7 (`c < 0`).** On the ray `rho_l = rho_0 - l|c|` decreases linearly. Theorem A3.2 remains valid while
`rho_l > 0`; with `J_T = 0` the first-order angular gain is exactly `rho_0/(rho_0 - P|c|)`, unbounded as `P|c| -> rho_0`. If `rho_0/|c|` is an integer `n`,
then `x_n = 0` and `Pi` is undefined (finite-time singularity). Otherwise the sign flips; for odd `f` the signed coefficient
obeys `rho -> rho - |c| sign(rho)` and enters the 2-cycle `{r, r - |c|}`, `0 < r < |c|`, on which `Pi(x_l)` alternates between
`u*` and `-u*`. The two-step tangent multiplier on that cycle is `(1 + mu/r)(1 + mu/(|c| - r))`.

*Proof.* For signed `rho` and odd `f`, `x' = (rho + sign(rho) c) u* + rho delta + sign(rho) J delta`, giving the one-step
multiplier `(|rho| I + J_T)/(|rho| + c)`; multiply the factors for `|rho| = r` and `|rho| = |c| - r`. ∎

**Table T3.1 — exact extrapolation gain `G(3 -> P_eval)`**, `kappa = rho_0/c`, `m = mu/c` (rational arithmetic).

| kappa | m | 3 -> 4 | 3 -> 6 | 3 -> 8 | decimal |
|---|---|---|---|---|---|
| 1/2 | -4 | -1/9 | -1/429 | -7/21879 | -0.11111, -0.00233, -0.00032 |
| 1/2 | -1 | 5/9 | 35/143 | 7/51 | 0.55556, 0.24476, 0.13725 |
| 1/2 | 0 | 7/9 | 7/13 | 7/17 | 0.77778, 0.53846, 0.41176 |
| 1/2 | 1/2 | 8/9 | 320/429 | 14336/21879 | 0.88889, 0.74592, 0.65524 |
| 1/2 | 2 | 11/9 | 5/3 | 19/9 | 1.22222, 1.66667, 2.11111 |
| 1/2 | 4 | 5/3 | 1615/429 | 3059/429 | 1.66667, 3.76457, 7.13054 |
| 1 | -4 | 0 | 0 | 0 | deadbeat (`rho_3 + mu = 0`) |
| 1 | -1 | 3/5 | 2/7 | 1/6 | 0.60000, 0.28571, 0.16667 |
| 1 | 0 | 4/5 | 4/7 | 4/9 | 0.80000, 0.57143, 0.44444 |
| 1 | 1/2 | 9/10 | 429/560 | 2431/3584 | 0.90000, 0.76607, 0.67829 |
| 1 | 2 | 6/5 | 8/5 | 2 | 1.20000, 1.60000, 2.00000 |
| 1 | 4 | 8/5 | 24/7 | 44/7 | 1.60000, 3.42857, 6.28571 |
| 4 | -4 | 3/8 | 1/12 | 7/264 | 0.37500, 0.08333, 0.02652 |
| 4 | -1 | 3/4 | 7/15 | 7/22 | 0.75000, 0.46667, 0.31818 |
| 4 | 0 | 7/8 | 7/10 | 7/12 | 0.87500, 0.70000, 0.58333 |
| 4 | 1/2 | 15/16 | 323/384 | 52003/67584 | 0.93750, 0.84115, 0.76946 |
| 4 | 2 | 9/8 | 11/8 | 13/8 | 1.12500, 1.37500, 1.62500 |
| 4 | 4 | 11/8 | 143/60 | 91/24 | 1.37500, 2.38333, 3.79167 |

Closed forms: `m = 1`: `G = 1`; `m = 0`: `G = (kappa + 3)/(kappa + P_eval)`; `m = 2`: `G = (kappa + P_eval + 1)/(kappa + 4)`.

**Verification.** Product formula: SymPy (`P <= 8`), mpmath 80 digits (relative error `< 1e-70`, complex `mu`), binary64
`loggamma` (`< 1e-12`). First-order law against the nonlinear tanh model (`d = 8`, `rho_0 = c = 1`): the discrepancy divided by
`eps^2` is 0.0362, 0.0335, 0.0300, 0.0276 for `P = 3, 4, 6, 8`, constant to 0.2% over `eps in {1e-2, 1e-3, 1e-4}`. Matrix Gamma law
against 4000 nonlinear steps of a controlled-spectrum block (`max Re mu = 0.6`): relative discrepancy `<= 1.4e-6`; fitted
exponents over `P in [1000, 4000]` are -0.411 (`c = 1`, predicted -0.400) and +0.315 (`c = 0.45`, predicted +0.333) — the
residual is the slowly decaying contribution of the subdominant modes. `c = 0`: predicted multipliers 1.118, 0.943, 0.901,
0.940 at `rho_0 = 1, 1.5, 2, 5` (threshold 1.25), nonlinear iterates match `(I + J_T/rho_0)^k delta_0` to 1e-4. `c = -0.4`:
coefficients `1, 0.6, 0.2, -0.2, 0.2, -0.2, ...`, two-step multipliers 0.810 (`r = 0.2`), 0.825 (`r = 0.1`).

### 5. S4 — terminal-only non-identifiability; truncated vs implicit gradients

Throughout, the loss `ell(u, t)` vanishes iff `u = t`.

**Proposition A4.1 (rotation family — corrected).** `d = 2`, `F_j(u) = (R_{phi_j} - I) u`, `phi_j = (phi_0 + 2 pi j)/P`,
target `t = R_{phi_0} u_0`. Every `j in Z` gives `u_P = t` exactly, and the signed angular error at depth `P + k` is
`k phi_j mod 2 pi = k phi_0/P + 2 pi (jk mod P)/P`. This takes exactly `P/gcd(k, P)` distinct values; when `P` divides `k` it
is the single value `(k/P) phi_0`. The family does **not** reach an arbitrary prescribed error.
(`P = 3`, `phi_0 = 0.9`: `{0.3, 2.394, 4.489}` at `k = 1`, `{0.9}` at `k = 3`, `{1.5, 3.594, 5.689}` at `k = 5`.)

*Proof.* `Phi = R_{phi_j}` on the circle, `R_{phi_j}^P = R_{phi_0 + 2 pi j} = R_{phi_0}`, and the residues `jk mod P` are exactly the
multiples of `gcd(k, P)`. ∎

**Proposition A4.2 (affine family — any error in `(0, pi/2)`).** `d = 2`, target `t = sqrt 2 (0, 1)`, start
`u_0 ∝ (-t_0, 1)`, `t_0 > 0`. For `a > 0` let

    F_a(u) = [[a - 1, s(a)], [0, 0]] u,    s(a) = t_0 a^P (a - 1)/(a^P - 1)   (s(1) = t_0/P).

Then `u_P = t` exactly for every `a > 0`, and the angular error at depth `P + k` is
`arctan( t_0 a^P (a^k - 1)/(a^P - 1) )`, a continuous function of `a` with limits 0 (`a -> 0`) and `pi/2` (`a -> infinity`).
Every `eps in (0, pi/2)` is attained.

*Proof.* `Pi(B Pi(x)) = Pi(B x)` for linear `B`, so `u_l = Pi(B^l u_0)`, `B = I + A`. In the chart `u ∝ (tau, 1)`, `B` acts as
`tau -> a tau + s`; the orbit is `tau_l = a^l tau_0 + s (a^l - 1)/(a - 1)`, which vanishes at `l = P` by the choice of `s`,
and `tau_{P+k} = s (a^k - 1)/(a - 1)`. The second coordinate stays positive, so there is no sign ambiguity. Intermediate
value theorem. ∎ (For `a < 1` the direction converges to the wrong point `tau = s/(1-a)`; for `a > 1` to `(1, 0)`.)

| P = 3, t_0 = 0.7 | eps = 0.01 | 0.5 | 1.0 | 1.5 |
|---|---|---|---|---|
| a at k = 1 | 0.267441 | 1.584103 | 3.153953 | 21.142754 |
| a at k = 3 | 0.242645 | 0.920686 | 1.305474 | 2.720957 |
| a at k = 5 | 0.241566 | 0.821997 | 1.073979 | 1.773233 |

**Proposition A4.3 (general interpolation).** Let `z_0, ..., z_{n-1} in S` be pairwise distinct, `z_n in S` arbitrary and
`A_0, ..., A_{n-1}` arbitrary matrices. With `C^infinity` bumps `chi_l` of disjoint supports, `chi_l(z_l) = 1`,
`D chi_l(z_l) = 0`, the block `F(u) = sum_l chi_l(u)[(z_{l+1} - z_l) + A_l (u - z_l)]` satisfies `Phi^l(z_0) = z_l` and
`DF(z_l) = A_l`. Hence zero terminal loss at depth `P_train` — indeed any loss supervised at finitely many depths on
finitely many inputs — constrains neither the later iterates nor any Jacobian on the trajectory.

*Proof.* The supports are disjoint, so `F(z_l) = z_{l+1} - z_l` and, because `D chi_l(z_l) = 0`, `DF(z_l) = A_l`;
`z_l + F(z_l) = z_{l+1}` already lies on `S`, so `Pi` leaves it unchanged. ∎

**Proposition A4.4 (two consecutive depths).** (a) If `ell(u_{P-1}, t) = ell(u_P, t) = 0` then `Phi(t) = t` and `u_l = t` for
all `l >= P-1` on that trajectory. (b) This does not imply stability: `F(u) = (u_1^2 - u_2^2, 2 u_1 u_2)/sqrt 2 - u` (`d = 2`)
gives `Phi` = angle doubling; `theta_0 = 2 pi/2^{P-1}` reaches `theta = 0` at depths `P-1`, `P` and stays, while
`F(u*) = 0`, `DF(u*) = I`, so `c = 0`, `J_T = 1`, `M = 2` and a perturbation `eta` of `theta_0` is `2^l eta` at depth `l`.
(c) If the two-depth zero loss holds for all inputs in an open set `Omega` with targets `t(u)`, and `t` is a local
diffeomorphism, then `Phi = id` on the open set `t(Omega)`, hence `M = I` at every target: the stability is exactly neutral
and a strict Lyapunov decrease with `gamma < 1` is impossible there.

*Proof.* (a) `u_{P-1} = u_P = t`. (b) direct computation. (c) `Phi(t(u)) = t(u)` on `Omega`; differentiate on `t(Omega)`. ∎

**Theorem A4.5 (truncated backprop vs implicit gradient).** Let `u*(theta)` be a fixed point of `Phi_theta` with
`1 not in spec(M)`, `A = P_perp(I + J)/(1 + c)`, `d_theta Phi = P_perp d_theta F/(1 + c)`. Then

    implicit gradient     g_inf = (d_theta Phi)^T (I - A^T)^{-1} grad ell(u*),
    P-step backprop       g_P   = (d_theta Phi)^T sum_{k<P} (A^T)^k grad ell(u*)       (u_0 = u*, u_0 independent of theta),
    truncation identity   g_inf - g_P = (d_theta Phi)^T (A^T)^P (I - A^T)^{-1} grad ell(u*).

Hence `|g_inf - g_P| <= ‖d_theta Phi‖ ‖M^P‖ |(I - M^T)^{-1} P_perp grad ell|`: the truncation error decays like `rho(M)^P`
asymptotically, with the transient caveat of A2(g). If `rho(M) > 1`, `g_P` diverges although `g_inf` exists. For a general
trajectory, `g_P = sum_{k<P} (d_theta Phi(u_{P-1-k}))^T [prod_{j=P-k}^{P-1} DPhi(u_j)]^T grad ell(u_P)`, plus
`(du_0/d theta)^T [prod_{j<P} DPhi(u_j)]^T grad ell(u_P)` if the input depends on `theta`.

*Proof.* Differentiate `u* = Phi_theta(u*)`: `(I - A) du* = d_theta Phi d theta`, and `I - A` is invertible on `R^d` because
`spec(A) = spec(M) ∪ {0}`. Unrolling gives the finite geometric sum; subtract. ∎

Example (`d = 9`, tanh block, `rho(M) = 0.7579`; implicit gradient agrees with a finite difference through the re-converged
fixed point to 4e-9; the identity holds to 4e-15):

| P | 1 | 2 | 3 | 4 | 6 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| relative truncation error | 0.807 | 0.648 | 0.515 | 0.405 | 0.245 | 0.145 | 0.0163 | 1.93e-4 |
| rho(M)^P | 0.758 | 0.574 | 0.435 | 0.330 | 0.190 | 0.109 | 0.0119 | 1.41e-4 |

At `P_train = 3` the unrolled gradient misses half of the fixed-point gradient.

### 6. S5 — Lyapunov statement

**Proposition A5.1.** Let `V >= 0`, `Omega` forward invariant, `V(Phi(u)) <= gamma V(u)` on `Omega`. Then
`V(u_P) <= gamma^P V(u_0)` for all `P` and all `u_0 in Omega`. A sublevel set `{V <= v_0}` on which the decrease holds with
`gamma <= 1` is automatically forward invariant. (Induction.)

**Proposition A5.2 (visited iterates are not enough).** `F(u) = (R_phi - I) u`, `phi = 0.3`, `theta_0 = -1`, target `theta = 0`,
`V = theta^2`: `V = 1, 0.49, 0.16, 0.01, 0.04, 0.25, 0.64, 1.21`. The decrease `V(u_{l+1}) <= 0.49 V(u_l)` holds at every
visited training iterate `l = 0, 1, 2` (`P_train = 3`), and `V` grows at every later depth (ratios 4, 6.25, 2.56, 1.89).

**Theorem A5.3 (a-posteriori extrapolation certificate).** Let `ubar in S` (the last training iterate), let `dist` be the
geodesic distance on `S`, `C_r = {dist(u, ubar) <= r}` with `r` less than a quarter great circle, and let
`kappa(u) = ‖DPhi(u)|_{T_u S}‖_2`. Suppose `kappa(u) <= m + L dist(u, ubar)` on `C_r` (true if `kappa` is `L`-Lipschitz, with
`m = kappa(ubar)`), and put `s = dist(ubar, Phi(ubar))`. If

    h := 2 L s/(1 - m)^2 < 1    and    r_- := (1 - m)(1 - sqrt(1 - h))/L <= r,

then: `Phi(C_{r_-}) ⊂ C_{r_-}`; `Phi` is a contraction on `C_{r_-}` with constant `q = 1 - (1 - m) sqrt(1 - h) < 1`; there is a
unique fixed point `u* in C_{r_-}`; and for all `k >= 0`

    dist(Phi^k(ubar), u*) <= q^k r_- ,    r_- = 2s/((1 - m)(1 + sqrt(1 - h))) in [s/(1-m), 2s/(1-m)].

Moreover `V(u) = dist(u, u*)^2` satisfies `V(Phi(u)) <= q^2 V(u)` on `C_{r_-}`: a strict discrete Lyapunov function with
`gamma = q^2` on a forward-invariant set containing every later iterate.

*Proof.* For `u in C_r` with `t = dist(u, ubar)`, push the unit-speed geodesic from `ubar` to `u` through `Phi`; its image has
speed at most `m + L tau`, so `dist(Phi(u), Phi(ubar)) <= m t + L t^2/2`. Hence `Phi(C_r) ⊂ C_r` whenever
`s + m r + L r^2/2 <= r`; `r_-` is the smaller root of that quadratic, which exists iff `h <= 1`. Caps smaller than a
hemisphere are geodesically convex, so for `u, v in C_r` the same argument gives `dist(Phi u, Phi v) <= (m + L r) dist(u, v)`,
and `m + L r_- = q`. Banach's theorem on the complete space `C_{r_-}`. ∎

*Neighbourhood size.* The decrease must be certified on a cap of radius `r_-`, between `s/(1-m)` and `2s/(1-m)`, around the
last training iterate. *Sharpness.* The scalar majorant `t -> s + m t + L t^2/2` satisfies the hypotheses with equality and
has no fixed point when `2 L s > (1 - m)^2` (checked at `s = 0.124` vs `0.126`, `m = 1/2`, `L = 1`). *Sufficient, not
necessary.* In A5.2, `m = 1`: no certificate.

Example: circle map `g(theta) = theta - 0.6 sin theta`, realised as the post-norm block `F(u) = (R(-0.6 u_2/sqrt 2) - I) u`;
`kappa = |1 - 0.6 cos theta|`, `L = 0.6` (per radian).

| theta_P | m | s | h | r_- | q | gamma = q^2 |
|---|---|---|---|---|---|---|
| 0.05 | 0.4007 | 0.0300 | 0.1002 | 0.0514 | 0.4316 | 0.1863 |
| 0.10 | 0.4030 | 0.0599 | 0.2017 | 0.1060 | 0.4666 | 0.2177 |
| 0.20 | 0.4120 | 0.1192 | 0.4137 | 0.2296 | 0.5497 | 0.3022 |
| 0.30 | 0.4268 | 0.1773 | 0.6476 | 0.3882 | 0.6597 | 0.4352 |
| 0.40 | 0.4474 | 0.2337 | 0.9181 | 0.6574 | 0.8418 | 0.7086 |
| 0.50 | 0.4735 | 0.2877 | 1.2450 | no certificate (the iteration still converges) | | |

### 7. S6 — halting with a KL prior (soft Snell envelope)

`p0(l) = lam0 (1 - lam0)^{l-1}` for `l < P`, `p0(P) = (1 - lam0)^{P-1}`; `a_0 = logit(lam0)`;
`L(q) = sum_l q_l ell_l + beta KL(q || p0)`.

**Theorem A6.1 (Gibbs).** `L` is strictly convex on the simplex with unique minimiser `q*_l = p0(l) e^{-ell_l/beta}/Z`,
`Z = sum_l p0(l) e^{-ell_l/beta}`, and `min L = -beta log Z`.

*Proof.* `L(q) = beta KL(q || q*) - beta log Z`. (Equivalently: KKT multiplier `nu = beta - beta log Z`, Hessian
`beta diag(1/q_l)`.) ∎

**Theorem A6.2 (backward recursion, optimal hazards).** `W_P = ell_P`,
`W_l = -beta log( lam0 e^{-ell_l/beta} + (1 - lam0) e^{-W_{l+1}/beta} )` gives `W_1 = -beta log Z`, and the hazards of `q*` satisfy
`logit(lam*_l) = a_0 + (W_{l+1} - ell_l)/beta` for `l < P`.

*Proof.* `e^{-W_l/beta}` is the partition function of the problem restarted at depth `l`; unrolling gives `Z`. The conditional
stop probability is `lam*_l = lam0 e^{-ell_l/beta}/e^{-W_l/beta}`; take odds. ∎

**Theorem A6.3 (exact adjoints).** (a) `dW_1/d ell_l = q*_l`; hence `grad_theta W_1 = sum_l q*_l grad_theta ell_l` — the
effective multi-depth supervision weights are `q*`, and no gradient flows through an optimal gate (envelope theorem).

(b) For an arbitrary policy with logits `a_l` (`l < P`), define the policy value `V_P = ell_P`,
`V_l = lam_l ell_l + beta kl(lam_l || lam0) + (1 - lam_l) V_{l+1}` (binary KL). Then `L = V_1`, `dL/d ell_l = q_l`, and

    dL/da_l = S_{l-1} lam_l (1 - lam_l) [ ell_l - V_{l+1} + beta (a_l - a_0) ]
            = q_l (1 - lam_l) c_l - lam_l sum_{j>l} q_j c_j ,     c_j = ell_j + beta log(q_j/p0(j)).

The gradient vanishes iff `a_l = a_0 + (V_{l+1} - ell_l)/beta` for all `l`, which is A6.2. The logit of the last depth never
enters `L` (`lam_P = 1`), so a gate receives no training signal from the state at depth `P_train`.

*Proof.* (a) `dW_l/d ell_l = lam*_l`, `dW_l/dW_{l+1} = 1 - lam*_l`; multiply. (b) KL chain rule
`KL(q || p0) = sum_{l<P} S_{l-1} kl(lam_l || lam0)` gives `L = V_1`; `V_1` depends on `a_l` only through
`S_{l-1} V_l`, `d kl(lam || lam0)/d lam = logit(lam) - a_0` and `d lam/da = lam(1 - lam)`. The second form follows from
`c_l - C_l = ell_l - V_{l+1} + beta(a_l - a_0)`, `C_l` the conditional cost-to-go. ∎

**Proposition A6.4 (limits).** `beta -> 0`: `W_l -> min(ell_l, W_{l+1}) = min_{j>=l} ell_j` (hard Snell envelope), with
`W_1 = ell_{l*} - beta log p0(l*) + o(beta)`. `beta -> infinity`: `q* -> p0` and
`W_1 = E_{p0}[ell] - Var_{p0}(ell)/(2 beta) + O(beta^{-2})`. With `1 - lam0 = e^{-tau/beta}`, `tau > 0` fixed:
`W_l -> min(ell_l, tau + W_{l+1})` — hard stopping with per-step cost `tau`.

**Theorem A6.5 (infinite horizon, state feedback — corrected).** `(T W)(u) = -beta log( lam0 e^{-ell(u)/beta} + (1 - lam0) e^{-W(Phi(u))/beta} )`.

(a) In `Z = e^{-W/beta}` the operator is affine: `Z -> lam0 e^{-ell/beta} + (1 - lam0) Z∘Phi`; it is a sup-norm contraction with
modulus exactly `1 - lam0`, and for `ell` bounded below its unique bounded fixed point is
`Z*(u) = sum_{k>=0} lam0 (1 - lam0)^k e^{-ell(Phi^k u)/beta}`. So `W* = -beta log Z*` is the Gibbs free energy for the
geometric prior on the number of further steps.

(b) In `W`, `T` is monotone and non-expansive. If `ell_min <= ell <= ell_min + Delta`, the order interval
`X = {ell_min <= W <= ell_min + Delta + beta log(1/lam0)}` is invariant, contains `W*`, and `T` is a contraction on `X` with
modulus

    kappa = (1 - lam0)/((1 - lam0) + lam0 e^{-Delta/beta})   in [1 - lam0, 1),

which is attained on `X` (at `ell(u) = ell_max`, `W(Phi u) = ell_min`). `kappa -> 1 - lam0` as `beta -> infinity`, `kappa -> 1` as `beta -> 0`.

(c) `T` is not a contraction on all bounded functions: for constant `ell`, `|T(-K) - T(-K-1)| -> 1` as `K -> infinity`.

*Proof.* (a) Substitution; the composition operator has norm 1; Neumann series. (b) `d(TW)(u)/dW(Phi u) = 1 - lam_W(u)` with
`1 - lam_W = 1/(1 + (lam0/(1-lam0)) e^{(W(Phi u) - ell(u))/beta})`; on `X`, `W(Phi u) - ell(u) >= -Delta`. Invariance:
`W >= ell_min` implies `TW >= ell_min`, and `TW <= ell - beta log lam0` always. Mean value theorem. (c) direct. ∎

**Theorem A6.6 (horizon mismatch of the optimal gate).** Along an orbit, with `Z^inf_l = Z*(u_l)`, `W^inf = -beta log Z^inf`:
`Z^(P)_l - Z^inf_l = (1 - lam0)^{P-l} (e^{-ell_P/beta} - Z^inf_P)` and, for `l < P`,

    logit lam^(P)_l - logit lam^inf_l = -log( 1 - S_l eps_P ),
    S_l = prod_{j=l+1}^{P-1} (1 - lam^inf_j),    eps_P = 1 - e^{(W^inf_P - ell_P)/beta}.

So `|logit lam^(P)_l - logit lam^inf_l| <= |ell_P - W^inf_P|/beta`, with equality at `l = P-1`, and the mismatch at earlier
depths is discounted by the infinite-horizon survival probability from `l+1` to `P`. If later depths still improve
(`W^inf_P < ell_P`) the horizon-`P` gate halts too eagerly at every depth. In addition the horizon-`P` policy forces
`lam_P = 1` and leaves the gate untrained at depths `>= P` (A6.3). This is the mis-specification of a gate trained with
`P_train` and used with `P_eval > P_train`.

*Proof.* Finite horizon is value iteration started from `W = ell` at depth `P`, and the `Z`-recursion is affine with factor
`1 - lam0`. Use `logit lam_l = a_0 + (W_{l+1} - ell_l)/beta` and `1 - lam^inf_j = (1 - lam0) Z^inf_{j+1}/Z^inf_j`. ∎

Example `ell_l = 2 * 0.6^l`, `beta = 0.2`, `lam0 = 0.3` (`lam^inf_l = 0.0034, 0.0263, 0.0799, 0.1442, 0.1982, 0.2361, 0.2607, 0.2761`):

| P | logit(lam^(P)_l) - logit(lam^inf_l), l = 1..P-1 | E[depth] |
|---|---|---|
| 3 | 1.25286, 1.32288 | 2.8853 |
| 4 | 0.62571, 0.64951, 0.73228 | 3.7386 |
| 6 | 0.14037, 0.14446, 0.15805, 0.18733, 0.23959 | 5.1218 |
| 8 | 0.02803, 0.02880, 0.03134, 0.03672, 0.04600, 0.06066, 0.08296 | 5.9952 |

**Theorem A6.7 (Lyapunov decrease, `ell = V`).**

(a) *Hazard bracket.* If `V >= 0` and `V∘Phi <= gamma V` along the orbit, the infinite-horizon optimal gate satisfies

    a_0 - V(u)/beta  <=  logit lam*(u)  <=  a_0 - (1 - gamma) V(u) / ((1 - (1 - lam0) gamma) beta)  <=  a_0 .

For exact geometric decrease the hazard increases monotonically along the orbit, towards `lam0`.

(b) *Linear gates are chordal-Lyapunov gates.* On the RMS sphere `|u - t|^2 = 2d - 2<u, t>` is affine in `u`. With
`V(u) = |u - u*|^2`, the gate `w = (2 k/beta) u*`, `b = a_0 - 2 d k/beta` has logit exactly `a_0 - k V(u)/beta`. By (a) the
choice `k = k_- := (1 - gamma)/(1 - (1 - lam0) gamma)` is within `(1 - k_-) V(u)/beta` of the optimal logit, uniformly.

(c) *Hard stopping depth with per-step cost `tau`* (limit of A6.4). If `V(u_n) = gamma^n V_0` exactly, the minimiser of
`V(u_n) + n tau` over `n >= 0` is

    n* = 0 if V_0 (1 - gamma) <= tau,   otherwise   n* = ceil( log(V_0 (1 - gamma)/tau) / log(1/gamma) ),

equivalently: stop at the first state with `V(u) <= tau/(1 - gamma)`. Under two-sided bounds
`gamma_- V <= V∘Phi <= gamma_+ V` the smallest optimal depth satisfies

    ceil( log(V_0(1 - gamma_+)/tau)/log(1/gamma_-) )^+  <=  n*  <=  ceil( log(V_0(1 - gamma_-)/tau)/log(1/gamma_+) )^+ ,

and with only the upper bound, `n* <= min_m (m + gamma^m V_0/tau)`.

*Proof.* (a) `W*(Phi u) = -beta log sum_k w_k e^{-V(Phi^{k+1}u)/beta}`, `w_k = lam0 (1 - lam0)^k`. Jensen:
`W*(Phi u) <= sum_k w_k gamma^{k+1} V(u) = lam0 gamma V(u)/(1 - (1 - lam0) gamma)`; and `W* >= 0`. Monotonicity: for
`g(v) = -beta log sum_k w_k e^{-v gamma^{k+1}/beta} - v`, `g'(v) = sum_k pi_k gamma^{k+1} - 1 < 0`. (b) expand the square.
(c) The increments `c_{n+1} - c_n = tau - V_0 gamma^n (1 - gamma)` are increasing, so `c_n` is convex and its first minimiser
is the first `n` with `V_0 gamma^n (1 - gamma) <= tau`. Two-sided: if `V_n (1 - gamma_+) > tau`, one more step strictly
helps; if `V_n (1 - gamma_-) <= tau`, then `V_{n+j} + j tau >= V_n` for all `j` because `1 - gamma_-^j <= j(1 - gamma_-)`. ∎

Example `V_0 = 2`, `gamma = 0.6`, `tau = 0.05`: `n* = 6`, threshold `tau/(1 - gamma) = 0.125`, hard value 0.393312. Soft
recursion with `1 - lam0 = e^{-tau/beta}`: `W_0 = 0.2027, 0.3513, 0.3925` for `beta = 0.5, 0.05, 0.005`, the mode of `q*` is
depth 6 throughout, and `q*_6 > 0.999` at `beta = 5e-5`. Closed form agrees with brute force on 300 random instances.

### 8. Floating-point bounds (unit roundoff `u`)

**A7.1 Normalisation.** With recursive summation, `fl(Pi(y)) = (1 + eps_r)(Pi(y) + e)` with
`|eps_r| <= (d/2 + 3) u + O(u^2)` and `|e_i| <= u |Pi(y)_i|`, so `|e|_2 <= u sqrt(d)`: the radial error grows with `d`
(`log_2 d` with pairwise summation) but the angular error is one rounding, independent of `d` and of the summation order.
*Proof.* The sum of `d` rounded squares has relative error `gamma_d`, the square root halves it and adds `u`, forming
`sqrt(d)/|y|` adds two more; all of that is one common factor. Only the final multiplication is component-specific. ∎
Binary32, every operation rounded (`explore_rounding.py`, `d in {7, 61, 1024, 4096}`): radial error up to 26 u at `d = 4096`,
angular error at most 0.66 u.
The squared norm must be pre-scaled: the naive `sum y_i^2` returns the zero vector silently for `|y| ~ 1e160` and `0/0`
for `|y| ~ 1e-170` (tested).

**A7.2 Low-mantissa state storage.** Store the state after every step in a format with roundoff `u` (for `(1,8,7)`
round-to-nearest, `u = 2^-8`; the bound also holds with the charter's `2^-7`). Then
`uhat_{l+1} = Phi(uhat_l) + eps_{l+1}`, `|eps|_2 <= u sqrt(d)`, and to first order near a stable fixed point

    limsup_l |uhat_l - u*|_2  <=  u sqrt(d) sum_{k>=0} ‖A^k‖_2 ,     A = DPhi(u*) = P_perp (I + J)/(1 + c),

which is `u sqrt(d)/(1 - q)` when `‖A‖_2 = q < 1`. Measured floors (160 steps, `F` evaluated in binary64):

| d, r | rho | sum ‖A^k‖_2 | `(1,8,7)`: floor / bound | 12 bits | 16 bits |
|---|---|---|---|---|---|
| 16, 12 | 0.738 | 7.016 | 1.46e-2 / 1.10e-1 | 6.3e-4 / 6.9e-3 | 4.0e-5 / 4.3e-4 |
| 64, 32 | 0.656 | 5.251 | 2.29e-2 / 1.64e-1 | 1.0e-3 / 1.0e-2 | 8.7e-5 / 6.4e-4 |
| 61, 17 | 0.645 | 5.534 | 2.73e-2 / 1.69e-1 | 1.3e-3 / 1.1e-2 | 7.5e-5 / 6.6e-4 |

The bound holds with a margin of 6 to 11 and the floor scales linearly in `u`. The gradient computed by the reverse sweep
along the rounded trajectory (`d = 16`, `P = 3`) has relative error 1.6e-3, 1.2e-4, 8.5e-6 at 8, 12, 16 bits — also `O(u)`
(measured; not proven).

**A7.3 Soft-Snell recursion.** After recentring `ell -> ell - min ell` (the recursion is shift-equivariant), with every
scalar operation rounded, `Delta = max ell - min ell`, `L_0 = (P-1) log(1/(1-lam0)) + log(1/lam0)`:

    |fl(W_1) - W_1|  <=  4 (P-1) u (Delta + beta (L_0 + 1)) + 2 u max|ell|      (first order in u).

*Sketch.* Each step forms two arguments of magnitude at most `Delta/beta + L_0` with two roundings each, the log-sum-exp
derivative is a convex combination (no amplification), and the correction term `log1p(exp(-|.|)) <= log 2` adds a bounded
error. Over 3000 random instances per precision (`explore_rounding.py`; 250 in the test) the ratio of the measured error
to the bound is at most 0.39 at 8, 12 and 24 bits. Without recentring the hazard logits lose `u max|ell|/beta` (observed: `q*` wrong by 1.2e-7 at
`|ell|/beta = 1e9`). At `(1,8,7)` precision with `Delta/beta = 6`, `P = 8`, `lam0 = 0.3` the bound on the logit error
`|fl(W_1) - W_1|/beta` is about 1.2, which is useless: run the `P`-scalar halting recursion in binary32 even when the
states are stored in `(1,8,7)`.

### 9. Complexity and crossover model

Conventions: 1 flop = one of `+ - * / sqrt compare`; `tanh` evaluations counted separately; binary64 storage; state
dimension `N = d`; hidden width `r`; `F(u) = W2 tanh(W1 u)`. All counts below are exact and equal the counts of an
instrumented scalar-loop implementation (`test_f1a_complexity_table_and_no_regression_guard`).

| operation | flops | tanh | transient workspace (bytes) |
|---|---|---|---|
| forward step (post- or pre-norm), in place | `4Nr + 3N - r + 1` | `r` | `8(N + r)` |
| reverse tape per step (`u_l`, `h_l`, scale) | — | — | `8(N + r + 1)`; `2(N + r) + 8` with `(1,8,7)` storage |
| adjoint step, state cotangent only | `4Nr + 5N + 2r` | 0 | `8(N + r)` |
| adjoint step with `W1bar`, `W2bar` | `8Nr + 5N + 2r` | 0 | `8(N + r)` plus the `16Nr` gradient buffers |
| one normalised power step `v -> M v` (JVP) | `4Nr + 7N + 2` | 0 | — |
| `k`-step `rho(M)` estimator (AR(2) finish: 5 inner products) | `k(4Nr + 7N + 2) + 10N + O(1)` | 0 | `8(3N + r)` plus cached `8(N + r)` |
| gate (`<w,u> + b`, threshold) | `2N + 1` | 0 | 0 |

Wire scalars with the state split over `K` shards (columns of `W1` and rows of `W2` co-located with the state): forward
step `2K(r + 1)`, adjoint step `2K(r + 1)`, gate `K + 1`.

Halting: if the stop depth has law `q` on `{1..P}`, the expected cost is
`C_halt = sum_l q_l (l C_F + min(l, P-1) C_g)` against `P C_F` for fixed depth. With `g = C_g/C_F`, halting pays iff
`sum_l q_l (l + min(l, P-1) g) < P`; a sufficient condition is `E[depth] < P/(1 + g)`. **Guard:** evaluate `C_halt` for the
calibrated `q` and enable the gate only if `C_halt < P C_F`; otherwise run fixed depth. The guarded cost is
`min(C_halt, P C_F) <= P C_F` for every `N`, so there is no regression at `N = 1024` (or anywhere) by construction.

**Table T9.1** — `r = N/4`, `k = 20`, `K = 4`, `P_eval = 8`, reference halting law = soft-Snell optimum of the example in A6.6
(`E[depth] = 5.9952`).

| N | r | forward flops | adjoint (full) | power step | estimator, k = 20 | gate | fwd bytes | tape bytes/step | wire/step | g | break-even E[depth]/P | fixed, P = 8 | guarded halting | saving |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 256 | 1,051,393 | 2,102,784 | 1,055,746 | 21,125,160 | 2,049 | 10,240 | 10,248 | 2,056 | 1.95e-3 | 0.99806 | 8,411,144 | 6,314,930 | 24.9% |
| 2048 | 512 | 4,199,937 | 8,399,872 | 4,208,642 | 84,193,320 | 4,097 | 20,480 | 20,488 | 4,104 | 9.76e-4 | 0.99903 | 33,599,496 | 25,202,706 | 25.0% |
| 4096 | 1024 | 16,788,481 | 33,576,960 | 16,805,890 | 336,158,760 | 8,193 | 40,960 | 40,968 | 8,200 | 4.88e-4 | 0.99951 | 134,307,848 | 100,696,830 | 25.0% |
| 8192 | 2048 | 67,131,393 | 134,262,784 | 67,166,210 | 1,343,406,120 | 16,385 | 81,920 | 81,928 | 16,392 | 2.44e-4 | 0.99976 | 537,051,144 | 402,559,367 | 25.0% |
| 16384 | 4096 | 268,480,513 | 536,961,024 | 268,550,146 | 5,371,166,760 | 32,769 | 163,840 | 163,848 | 32,776 | 1.22e-4 | 0.99988 | 2,147,844,104 | 1,609,781,591 | 25.1% |
| 32768 | 8192 | 1,073,831,937 | 2,147,663,872 | 1,073,971,202 | 21,479,751,720 | 65,537 | 327,680 | 327,688 | 65,544 | 6.10e-5 | 0.99994 | 8,590,655,496 | 6,438,214,648 | 25.1% |

Parameter storage is `16Nr` bytes (4.2 MB at `N = 1024`, 4.3 GB at `N = 32768`). With a fixed `r = 64` the gate ratio is
`g = 7.7e-3` at every `N` and the saving is 24.5%. Worst case `r = 1`: `g = 0.286`, break-even `E[depth]/P = 0.778`; a gate
that almost never stops early then costs more than fixed depth and the guard disables it (tested at `N = 1024` and `32768`).
At `N = 1024`, `r = 256` the gate pays whenever `E[depth] <= 7.984` of 8. The `k = 20` estimator costs 20.1 forward steps and
is an offline/validation tool; it is not on the inference path. Full table: `f1a_complexity.json`.

**What the `k`-step estimator certifies.** It converges like `(|lambda_3|/|lambda_1|)^k`: relative error at most 4e-4 at
`k = 20` and 6e-7 at `k = 40` on the `d = 12` examples of T2.1, but still 1–9% for `k` between 20 and 80 when the leading
moduli are within 5% of each other (`explore_certificate.py`). It is an estimate of `rho(M)`, not a bound. Its rigorous by-product is one-sided:
`|M^k v|/|v| <= ‖M^k‖_2`, a lower bound on the worst-case `k`-step extrapolation gain.

### 10. Open items (GAP) and follow-up conjectures

GAP list.

1. A7.2 is a first-order bound; a fully rigorous floor needs an explicit Lipschitz constant of `DPhi` for the block.
2. No rigorous upper bound on `rho(M)` or `‖M^k‖_2` from matrix-free products is given; A5.3 needs a Lipschitz constant `L`
   of `kappa`, which is not derived for the tanh block.
3. Marginal cases (`rho(M) = 1`; `max Re mu = c`) are settled only by examples, not classified.
4. A7.3 is a first-order derivation plus tests, not a complete rounding proof; the `O(u)` gradient error along a rounded
   trajectory is measured only.
5. A6.7(b) bounds the logit error of the best linear gate but not the resulting excess objective.
6. Stochastic per-depth losses (conditional expectations inside the Snell recursion) are not treated; everything in
   section 7 is for a deterministic orbit.

Follow-up conjectures.

* **F1-A.1 (Chebyshev radius schedule).** The pre-norm tangent propagator is the polynomial
  `p(mu) = prod_l (rho_l + mu)/(rho_l + c)` with roots `-rho_l` and `p(c) = 1`. If the radii may be chosen freely (a learned
  per-depth radial gain) and `spec(J_T) ⊂ [-Lambda, -lambda]`, the classical Chebyshev minimax property gives the minimal
  worst-case gain over `P` steps, `1/T_P((Lambda + lambda + 2c)/(Lambda - lambda))`, attained when `{-rho_l}` are the Chebyshev
  nodes of `[-Lambda, -lambda]` — geometric in `P`, against `P^{-(c + lambda)/c}` for the arithmetic schedule
  `rho_l = rho_0 + l c`. Numerically (`explore_followups.py`, `c = 1`, spectrum in `[-4, -0.5]`, `P = 8`): 1.06e-4 against
  3.9e-3 for the best arithmetic schedule and 2.2e-2 for `rho_0 = 1`. Open: (i) the complex-spectrum version is a Remez
  problem on the spectral set (link to Track B); (ii) conjecture: with a non-normal `J_T` the optimal schedule minimises
  `‖p(J_T)‖_2` and is governed by the pseudospectrum, not the spectrum; (iii) realisability by a block that controls its own
  radial gain `alpha(u)`.
* **F1-A.2 (consistency–contraction trade-off).** If the depth-`P-1` and depth-`P` errors are at most `eps` on an open set of
  inputs whose targets fill a ball of radius `R >> sqrt(eps/L)`, and `DPhi` is `L`-Lipschitz, then every singular value of `M`
  at those targets satisfies `|sigma_i - 1| <= 2 sqrt(2 L eps)` (Landau-type inequality applied to `Phi - id`); hence a
  Lyapunov rate `gamma` forces multi-depth error `eps >= (1 - sqrt(gamma))^2/(8L)`. A4.4(c) is the case `eps = 0`.
* **F1-A.3 (norm-based finite-depth criterion).** For post-norm blocks the worst-case extrapolation gain from `P_train` to
  every `P_eval` is at most 1 iff `sup_k ‖M^k‖_2 <= 1`, and penalising `‖DPhi(u_P) P_{u_P}‖_2` (one JVP+VJP power iteration,
  `≈ 8Nr` flops per sweep) together with the residual `s` of A5.3 is the cheapest training-time surrogate that implies
  `h < 1`; conjecture: among surrogates using only the visited iterates and `O(1)` Jacobian products, none certifies
  extrapolation without a Lipschitz bound on `DPhi` (A4.3 makes this precise for zeroth- and first-order data).

### 11. Files

* `PART_A.md` — this document.
* `test_f1_dynamics.py` — 36 tests, helpers `_f1a_*`, complexity dict from `_f1a_complexity_table()`.
* `f1a_complexity.json` — complexity model for `r = N/4`, `r = 64`, `r = 1`.
* `explore_s1_adjoint.py`, `explore_s2_postnorm.py`, `explore_s3_prenorm.py`, `explore_s4_s5.py`, `explore_s6_halting.py`,
  `explore_extra.py`, `explore_rate_estimators.py`, `explore_rounding.py`, `explore_certificate.py` — exploratory scripts.
* `explore_followups.py` — numeric sanity check of follow-up F1-A.1 (not part of the proven results).
* `explore_tables.py`, `tables_output.txt` — regenerates every table in this file.


# Part B — Minimax multi-depth supervision weights

*Merged from `scratch/coord-3/f1-pep/PART_B.md`.*

## F1 — Part B: minimax-optimal multi-depth supervision weights via a performance-estimation SDP

Coordinator `math-swarm-3-stochastic-dynamical`, agent `f1-pep`. Scratch deliverable (not yet registered).
`PART_B.md` is generated from `PART_B.template.md` + `f1b_tables.json` by `f1b_md_tables.py`; edit the template.

### 0. Status board

| Target | Lead's conjecture | Verdict | Where |
|---|---|---|---|
| W1 two-depth closed form | $E_k=\varepsilon\sqrt{a^2/w_P+b^2/w_{P-1}}$, optimum $\varepsilon(a+b)$ at $w_P:w_{P-1}=a:b$ | **PROVEN** (primal instance + inequality chain; SDP agrees to $10^{-8}$) | Thm B1 |
| W2 terminal-only | $E_k=\infty$ without a bound on $d_0$; finite closed form once $d_0\le D$ | first half **PROVEN**; second half **CORRECTED**: for $\Lambda\ge1$ the bound $D$ does *not* help unless $P\mid k$ ($E_k=\infty$, proven). Exact value proven for $P\mid k$ (all $\Lambda$) and for $P/\gcd(P,k)$ even ($\Lambda<1$); otherwise proven two-sided bounds + **NUMERICAL** closed form (240 SDP instances, rel. err $\le1.4\cdot10^{-5}$) | Thm B6 |
| W3 global optimum | "3+ depths beat two depths for $\Lambda<1$, not for $\Lambda\ge1$" | **REFUTED for $\Lambda\ge1$ / PROVEN in corrected form**: for every $\Lambda>0$, $P\ge3$, $k\ge1$ three depths strictly beat the best two-depth weighting. Exact optimum **PROVEN** for $P=2$ (all $k$), $P=3$ (all $k$, explicit dual certificate), and $(P-1)\mid k$ (all $P$). $P\ge4$ otherwise: proven two-sided bounds + **NUMERICAL** tables | Thm B0, B4, B5, Cor B3 |
| W4 sensitivity | — | **PROVEN** (absolute minimax = design for $\Lambda_{hi}$; two-depth minimax-regret weight in closed form); heuristics table **NUMERICAL** | Prop B8, Lemma B9 |
| W5 sphere | — | short rigorous remark (what survives, what does not, small-angle transfer with explicit constants) | Remark B10 |

**Headline.** Supervising three or more depths strictly beats the best two-depth weighting for **every** $\Lambda>0$
(contraction, nonexpansive *and* expansive) as soon as $P\ge3$. For the three-depth window and $k=1$ the exact gain is
$E_3^\star/E_2^\star=\sqrt{1+4\Lambda^2}/(1+2\Lambda)\in[1/\sqrt2,1)$ (minimum at $\Lambda=\tfrac12$; $\sqrt5/3=0.745$ at $\Lambda=1$;
$\sqrt{10}/4=0.791$ at $\Lambda=1.5$). With $P=4$ the SDP optimum is $0.39$–$0.74$ of the two-depth optimum on the requested grid.

Two further things the lead did not ask for but which change the picture:

* the weight-design problem is *exactly dual* to a sup-norm adversary problem (Thm B0), so the joint min-max is one SDP and
  every optimal weight vector is a normalised Lagrange multiplier;
* optimal weights depend strongly on the evaluation depth $k$: when $(P-1)\mid k$ the optimum supervises **only the first and the
  last depth**, and for $\Lambda\ge1$ those same weights have worst case $=\infty$ at every other $k$ (Prop B7). A robust
  multi-$k$ design is again a single SDP (§4.6) and costs only 9–14 % in the worst case.

Epistemic convention: **PROVEN** = explicit primal instance (lower bound) *and* explicit dual certificate / inequality chain
(upper bound), both checked by `test_f1_pep.py` and, for the certificates, symbolically by `f1b_verify_certificate_symbolic.py`.
**NUMERICAL** = SDP optimum only (CLARABEL through cvxpy, typical accuracy $10^{-8}$).

---

### 1. Setting and notation

* $H$ real Hilbert space of arbitrary dimension; $\Phi:H\to H$ is $\Lambda$-Lipschitz, $\Lambda>0$:
  $|\Phi(x)-\Phi(x')|\le\Lambda|x-x'|$.
* Trajectory $u_{l+1}=\Phi(u_l)$, $l\ge0$; target $y^\star\in H$ (**not** assumed to be a fixed point); $d_l:=|u_l-y^\star|$.
* Training depth $P\ge2$, evaluation depth $n:=P+k$, $k\ge1$; weights $w\in\Delta_P$ (simplex) on depths $1..P$.
* Worst-case extrapolation error
  $$E_k(w):=\sup\Big\{d_{P+k}\;:\;(H,\Phi,u_0,y^\star)\ \text{with}\ \textstyle\sum_{l=1}^{P}w_ld_l^2\le\varepsilon^2\Big\}.$$
  Everything is positively homogeneous, $E_k(w)=\varepsilon\,E_k(w)|_{\varepsilon=1}$; we put $\varepsilon=1$ in proofs.
* $a=a_k:=\sum_{j=0}^{k}\Lambda^j$, $b=b_k:=\sum_{j=1}^{k}\Lambda^j$ ($a=1+b$);
  $\sigma_m:=\sum_{i=0}^{m-1}\Lambda^{2i}$; for odd $k=2q-1$: $T:=\Lambda\sigma_q=\Lambda+\Lambda^3+\dots+\Lambda^{k}$.
* $V^\star(\Lambda,P,k):=\min_{w\in\Delta_P}E_k(w)^2/\varepsilon^2$ (the quantity tabulated below); $E^\star=\varepsilon\sqrt{V^\star}$.

**Lemma 1.1 (chain).** For $i<j$ and $m\ge0$: $|u_{i+m}-u_{j+m}|\le\Lambda^m|u_i-u_j|$. (Induction on $m$.)

---

### 2. Reduction to an SDP and the design duality

#### Proposition B2 (finite configurations; Kirszbraun)

Call $(u_0,\dots,u_n;y^\star)$ in a Hilbert space *admissible* if
$$(L_{ij})\qquad |u_{i+1}-u_{j+1}|\le\Lambda|u_i-u_j|\qquad(0\le i<j\le n-1).$$
1. $E_k(w)=\sup\{d_n:\ \text{admissible configurations with }\sum_lw_ld_l^2\le\varepsilon^2\}$.
2. The supremum is the same over all Hilbert spaces of dimension $\ge n+1=P+k+1$ (it can only be smaller in lower dimension).
3. The image $v=\Phi(y^\star)$ and the constraints $|u_{i+1}-v|\le\Lambda d_i$ are redundant.
4. If no bound on $d_0$ is imposed, $u_0$ and all constraints containing it can be dropped (dimension $\le P+k$).

*Proof.* (1, "$\le$") A trajectory of a $\Lambda$-Lipschitz map is admissible (Lemma 1.1, $m=1$).
(1, "$\ge$") Let the configuration be admissible, $S=\{u_0,\dots,u_{n-1}\}$ and $\varphi(u_i):=u_{i+1}$. $\varphi$ is well
defined (if $u_i=u_j$ then $(L_{ij})$ forces $u_{i+1}=u_{j+1}$) and $\Lambda$-Lipschitz on $S$. By Kirszbraun's theorem (applied to
$\varphi/\Lambda$; both spaces Hilbert) $\varphi$ extends to a $\Lambda$-Lipschitz $\Phi:H\to H$; its trajectory from $u_0$ is the
given configuration.
(3) The extension in the previous step defines $\Phi(y^\star)$ without any additional condition, so constraints involving $v$
never cut anything off. (Equivalently: the balls $B(u_{i+1},\Lambda d_i)$ have a common point — the classical
Kirszbraun intersection property.)
(2) Translate $y^\star$ to $0$. All quantities are functions of the Gram matrix $G=[\langle u_i,u_j\rangle]_{i,j=0}^{n}\succeq0$.
Factor $G=X^{\!\top}X$ with $X\in\mathbb R^{r\times(n+1)}$, $r=\operatorname{rank}G\le n+1$: the columns are an isometric copy of the
configuration in $\mathbb R^r$. Conversely a configuration in $\mathbb R^r$ lives in every $H$ with $\dim H\ge r$, and a
$\Lambda$-Lipschitz map of $\mathbb R^r$ extends to $H$ by precomposition with the orthogonal projection.
(4) Given admissible $u_1,\dots,u_n$ put $\rho=\max_{l\ge1}|u_l|$, $u_0:=Re$ with $|e|=1$, $R\ge\rho(1+2/\Lambda)$. Then
$|u_1-u_{j+1}|\le2\rho\le\Lambda(R-\rho)\le\Lambda|u_0-u_j|$, so $(L_{0j})$ holds for every $j$. $\square$

*Dimension count versus the lead's "Gram dimension $P+k+3$".* The unreduced point set $\{u_0..u_{P+k},y^\star,v\}$ has
$P+k+3$ points; anchoring $y^\star=0$ gives $P+k+2$, removing the redundant $v$ gives $P+k+1$, and dropping $u_0$ (no bound $D$)
gives the Gram dimension $P+k$ used below. Lipschitz constraints: $\binom{P+k-1}{2}$ (resp. $\binom{P+k}{2}$ with $u_0$).
Both reductions are confirmed numerically (`test_f1b_sdp_image_of_target_is_redundant_and_u0_is_irrelevant`).

*Low dimension caveat.* The extremal configurations below are 1-dimensional (Thm B1, B4) or 2-dimensional (Thm B5); in $H=\mathbb R$
the three-depth values of Thm B5 are upper bounds that need not be attained.

#### The SDPs

Index points $1..n$ ($u_0$ dropped), $A_{ij}:=(e_i-e_j)(e_i-e_j)^{\!\top}$ so that $\langle A_{ij},G\rangle=|u_i-u_j|^2$,
$B_{ij}:=A_{i+1,j+1}-\Lambda^2A_{ij}$.

**Adversary (primal), fixed $w$, $\varepsilon=1$:**
$$E_k(w)^2=\sup\ G_{nn}\quad\text{s.t.}\quad G\succeq0,\quad\langle B_{ij},G\rangle\le0\ (1\le i<j\le n-1),\quad\textstyle\sum_{l\le P}w_lG_{ll}\le1\quad[\,G_{00}\le D^2\ \text{if }u_0\text{ is kept}\,].$$

**Dual:**
$$\inf\ \tau\,[+\varsigma D^2]\quad\text{s.t.}\quad\tau\operatorname{Diag}(w)\,[+\varsigma e_0e_0^{\!\top}]+\sum_{i<j}\lambda_{ij}B_{ij}-e_ne_n^{\!\top}\succeq0,\qquad\tau,\lambda,\varsigma\ge0 .$$
Weak duality is one line: for feasible $G$ and dual-feasible $(\tau,\lambda)$,
$0\le\langle\tau\operatorname{Diag}(w)+\sum\lambda_{ij}B_{ij}-e_ne_n^{\!\top},G\rangle\le\tau\sum_lw_ld_l^2-d_n^2\le\tau-d_n^2$.

**Joint weight design (one SDP).** $w$ enters only through $\omega:=\tau w\ge0$, $\tau=\sum_l\omega_l$:
$$V^\star=\min\ \sum_{l=1}^{P}\omega_l\,[+\varsigma D^2]\quad\text{s.t.}\quad\operatorname{Diag}(\omega)\,[+\varsigma e_0e_0^{\!\top}]+\sum_{i<j}\lambda_{ij}B_{ij}-e_ne_n^{\!\top}\succeq0,\quad\omega,\lambda,\varsigma\ge0,$$
with optimal weights $w^\star=\omega/\sum_l\omega_l$. Implemented in `f1b_sdp.py::joint_dual_sdp`.

#### Theorem B0 (design duality: optimal weights = multipliers of a sup-norm adversary)

For a nonempty $S\subseteq\{1..P\}$ let
$$V_S:=\sup\{d_{P+k}^2:\ \text{admissible},\ d_l\le1\ \forall l\in S\},\qquad V^\star=V_{\{1..P\}} .$$
Then $\inf\{E_k(w)^2:\operatorname{supp}w\subseteq S\}=\varepsilon^2V_S$. If $V_S<\infty$ the infimum is attained at
$w=\omega/V_S$ where $\omega$ are optimal multipliers of the constraints $d_l^2\le1$, and every admissible configuration obeys
$d_{P+k}^2\le\sum_{l\in S}\omega_ld_l^2$.

*Proof.* "$\ge$": if $d_l\le1$ on $S$ and $\operatorname{supp}w\subseteq S$ then $\sum_lw_ld_l^2\le1$, so every configuration feasible
for $V_S$ is feasible for $E_k(w)$ (this also covers $V_S=\infty$).
"$\le$": the problem defining $V_S$ is a conic LP in $G$. It has a Slater point: $u_l=\delta\rho^le_l$ with orthonormal $e_l$,
$0<\rho<\Lambda$, $\delta$ small gives $G=\delta^2\operatorname{Diag}(\rho^{2l})\succ0$,
$\langle B_{ij},G\rangle=\delta^2(\rho^2-\Lambda^2)(\rho^{2i}+\rho^{2j})<0$, $G_{ll}<1$. With a strictly feasible primal and a
finite value, conic duality gives a dual optimum $(\omega,\lambda)$ with $\sum_{l\in S}\omega_l=V_S$ and
$\operatorname{Diag}(\omega)+\sum\lambda_{ij}B_{ij}-e_ne_n^{\!\top}\succeq0$, i.e. $d_n^2\le\sum_{l\in S}\omega_ld_l^2$ on admissible
configurations. Since $V_S\ge1$ (constant map $\Phi\equiv u$, $|u-y^\star|=1$), $w:=\omega/V_S\in\Delta$ and
$\sum w_ld_l^2\le1\Rightarrow d_n^2\le V_S$. $\square$

Consequences: $V_S$ is non-increasing in $S$ (extra supervised depths never hurt); $V^\star$ is non-decreasing in $\Lambda$
(nested map classes) and $V^\star\ge1$; to prove $V_S=c$ it suffices to exhibit **one** admissible configuration with
$d_l\le1$ on $S$, $d_n^2=c$, and **one** inequality $d_n^2\le\sum_{l\in S}\omega_ld_l^2$ with $\sum\omega_l=c$. All theorems
below are proved in exactly this form, so they do not depend on the abstract duality step.

---

### 3. W1 — two supervised depths

#### Theorem B1 (proven)

1. For every admissible configuration: $d_{P+k}\le a\,d_P+b\,d_{P-1}$.
2. This is tight: for all $d_{P-1},d_P\ge0$ there is a 1-D affine map of slope $\Lambda$ with equality.
3. For $w$ supported on $\{P-1,P\}$: $E_k(w)=\varepsilon\sqrt{a^2/w_P+b^2/w_{P-1}}$ ($=\infty$ if one of the two weights is $0$).
4. $\min$ over such $w$: $w_P=\dfrac{a}{a+b}$, $w_{P-1}=\dfrac{b}{a+b}$, value $E^\star_2=\varepsilon(a+b)=\varepsilon(1+2b)$; i.e.
   $V_{\{P-1,P\}}=(a+b)^2$ and, for $P=2$, $V^\star=(a+b)^2$.
5. Exact sub-optimality of any two-depth split, with $t:=a/(a+b)$:
   $$\frac{E_k(w)^2}{(E_2^\star)^2}=1+\frac{(w_P-t)^2}{w_P(1-w_P)} .$$

*Proof.* (1) $\Delta_l:=|u_{l+1}-u_l|$ satisfies $\Delta_{l+1}\le\Lambda\Delta_l$ by $(L_{l,l+1})$ and
$\Delta_{P-1}\le d_P+d_{P-1}$. Hence
$d_{P+k}\le d_P+\sum_{j=0}^{k-1}\Delta_{P+j}\le d_P+\sum_{j=1}^{k}\Lambda^j\Delta_{P-1}\le(1+b)d_P+b\,d_{P-1}$.
(2) $y^\star=0$, $u_{P-1}=-d_{P-1}$, $u_P=d_P$, $\Phi(x)=\Lambda x+c$ with $c=d_P+\Lambda d_{P-1}$:
$u_{P+j}=d_P+(\Lambda+\dots+\Lambda^j)(d_P+d_{P-1})$. The map is a bijection of $\mathbb R$, so $u_{P-2},\dots,u_0$ exist; embed
$\mathbb R\subset H$ and precompose with the projection.
(3) Upper bound: (1) and Cauchy–Schwarz,
$a\,d_P+b\,d_{P-1}\le\sqrt{a^2/w_P+b^2/w_{P-1}}\,\sqrt{w_Pd_P^2+w_{P-1}d_{P-1}^2}$. Lower bound: (2) with
$(d_P,d_{P-1})\propto(a/w_P,\,b/w_{P-1})$. If e.g. $w_{P-1}=0$ let $d_{P-1}\to\infty$ in (2).
(4) Minimise $a^2/x+b^2/(1-x)$. (5) $t^2/x+(1-t)^2/(1-x)-1=(t-x)^2/(x(1-x))$. $\square$

In multiplier form (Thm B0): $d_{P+k}^2\le(a+b)\,b\;d_{P-1}^2+(a+b)\,a\;d_P^2$.
Tests: `test_f1b_w1_*`, `test_f1b_sdp_weighted_adversary_matches_two_depth_formula_and_heuristics`.

| Lam | k | E*/eps = a+b | w_{P-1}, w_P = b/(a+b), a/(a+b) | uniform (1/2,1/2) | linear (1/3,2/3) |
|---|---|---|---|---|---|
| 0.5 | 1 | 2.00000 | (0.2500, 0.7500) | 2.2361 (×1.118) | 2.0310 (×1.016) |
| 0.8 | 1 | 2.60000 | (0.3077, 0.6923) | 2.7857 (×1.071) | 2.6038 (×1.001) |
| 0.9 | 1 | 2.80000 | (0.3214, 0.6786) | 2.9732 (×1.062) | 2.8009 (×1.000) |
| 1.0 | 1 | 3.00000 | (0.3333, 0.6667) | 3.1623 (×1.054) | 3.0000 (×1.000) |
| 1.1 | 1 | 3.20000 | (0.3437, 0.6563) | 3.3526 (×1.048) | 3.2008 (×1.000) |
| 1.5 | 1 | 4.00000 | (0.3750, 0.6250) | 4.1231 (×1.031) | 4.0156 (×1.004) |
| 0.5 | 2 | 2.50000 | (0.3000, 0.7000) | 2.6926 (×1.077) | 2.5062 (×1.002) |
| 0.8 | 2 | 3.88000 | (0.3711, 0.6289) | 4.0068 (×1.033) | 3.8925 (×1.003) |
| 0.9 | 2 | 4.42000 | (0.3869, 0.6131) | 4.5317 (×1.025) | 4.4484 (×1.006) |
| 1.0 | 2 | 5.00000 | (0.4000, 0.6000) | 5.0990 (×1.020) | 5.0498 (×1.010) |
| 1.1 | 2 | 5.62000 | (0.4110, 0.5890) | 5.7083 (×1.016) | 5.6958 (×1.013) |
| 1.5 | 2 | 8.50000 | (0.4412, 0.5588) | 8.5586 (×1.007) | 8.7196 (×1.026) |
| 0.5 | 3 | 2.75000 | (0.3182, 0.6818) | 2.9262 (×1.064) | 2.7514 (×1.001) |
| 0.8 | 3 | 4.90400 | (0.3980, 0.6020) | 5.0049 (×1.021) | 4.9500 (×1.009) |
| 0.9 | 3 | 5.87800 | (0.4149, 0.5851) | 5.9625 (×1.014) | 5.9654 (×1.015) |
| 1.0 | 3 | 7.00000 | (0.4286, 0.5714) | 7.0711 (×1.010) | 7.1414 (×1.020) |
| 1.1 | 3 | 8.28200 | (0.4396, 0.5604) | 8.3422 (×1.007) | 8.4899 (×1.025) |
| 1.5 | 3 | 15.25000 | (0.4672, 0.5328) | 15.2828 (×1.002) | 15.8531 (×1.040) |
| 0.5 | 5 | 2.93750 | (0.3298, 0.6702) | 3.1030 (×1.056) | 2.9376 (×1.000) |
| 0.8 | 5 | 6.37856 | (0.4216, 0.5784) | 6.4565 (×1.012) | 6.4894 (×1.017) |
| 0.9 | 5 | 8.37118 | (0.4403, 0.5597) | 8.4307 (×1.007) | 8.5839 (×1.025) |
| 1.0 | 5 | 11.00000 | (0.4545, 0.5455) | 11.0454 (×1.004) | 11.3578 (×1.033) |
| 1.1 | 5 | 14.43122 | (0.4654, 0.5346) | 14.4658 (×1.002) | 14.9865 (×1.038) |
| 1.5 | 5 | 40.56250 | (0.4877, 0.5123) | 40.5748 (×1.000) | 42.6812 (×1.052) |

(uniform and linear columns: exact values $\sqrt{2(a^2+b^2)}$ and $\sqrt{3b^2+\tfrac32a^2}$, shown with their ratio to the optimum.)

---

### 4. W3 — more than two supervised depths

#### 4.1 Theorem B4 (strides, sub-sampling, the commensurate case) — proven

1. **Stride bound.** For $s\ge1$, $m\ge1$, $l>s$: $d_{l+ms}\le(1+\beta)d_l+\beta d_{l-s}$, $\beta=\sum_{j=1}^{m}\Lambda^{sj}$.
2. **Sub-sampling.** If $g\mid(P-1)$ and $g\mid k$: $V^\star(\Lambda,P,k)\le V^\star(\Lambda^g,1+\tfrac{P-1}{g},\tfrac kg)$.
3. **Affine lower bound** (all $P,k,\Lambda$):
   $\sqrt{V^\star(\Lambda,P,k)}\ \ge\ L_{\rm aff}:=1+\dfrac{2\Lambda^{P-1}(1-\Lambda^k)}{1-\Lambda^{P-1}}$ ($=1+\tfrac{2k}{P-1}$ at $\Lambda=1$).
4. **Commensurate case.** If $(P-1)\mid k$:
   $$\sqrt{V^\star(\Lambda,P,k)}=1+2\beta,\qquad\beta=\sum_{j=1}^{k/(P-1)}\Lambda^{(P-1)j},$$
   attained by weights on the **first and last depth only**, $w_1=\dfrac{\beta}{1+2\beta}$, $w_P=\dfrac{1+\beta}{1+2\beta}$.
5. **Deep supervision of a contraction.** For $\Lambda<1$ and $s=\lfloor P/2\rfloor$: $1\le\sqrt{V^\star}\le1+\dfrac{2\Lambda^s}{1-\Lambda^s}$; so
   $E^\star\to\varepsilon$ geometrically in $P$.

*Proof.* (1) $\Psi:=\Phi^s$ is $\Lambda^s$-Lipschitz and $(u_{l-s},u_l,u_{l+s},\dots)$ is a $\Psi$-trajectory; apply Thm B1(1).
(2) The depths $1,1+g,\dots,P$ and $P+k$ of a $\Phi$-configuration form an admissible configuration for $\Lambda^g$ with the same
distances; so the sup defining the left side is over a subset.
(3) $y^\star=0$, $\Phi(x)=x^\ast+\Lambda(x-x^\ast)$ on $\mathbb R$ with $x^\ast=\frac{1+\Lambda^{P-1}}{1-\Lambda^{P-1}}$ (translation by
$2/(P-1)$ if $\Lambda=1$), $u_1=-1$. The orbit is monotone with $u_P=+1$, hence $|u_l|\le1$ for $1\le l\le P$, and
$u_{P+k}=1+2\Lambda^{P-1}(1-\Lambda^k)/(1-\Lambda^{P-1})$.
(4) Upper bound: (1) with $s=P-1$, $l=P$: $d_{P+k}\le(1+\beta)d_P+\beta d_1\le1+2\beta$; the weights follow from Thm B1(4) applied to
$\Psi$. Lower bound: (3), since $\Lambda^{P-1}(1-\Lambda^k)/(1-\Lambda^{P-1})=\beta$ when $(P-1)\mid k$.
(5) Lower bound: constant map. Upper: choose $l\in\{P-s+1,..,P\}$ with $l\equiv P+k\pmod s$; then $l-s\ge1$ and
$m=(P+k-l)/s\ge1$; apply (1) and $\beta\le\Lambda^s/(1-\Lambda^s)$. $\square$

#### 4.2 Theorem B5 (three supervised depths $P-2,P-1,P$; all $k$, all $\Lambda>0$) — proven

Let $P\ge3$, $S=\{P-2,P-1,P\}$. Then
$$V_S(\Lambda,k)=\begin{cases}\big(1+2\sum_{j=1}^{k/2}\Lambda^{2j}\big)^2,&k\ \text{even},\\[4pt]1+4T^2,\quad T=\Lambda+\Lambda^3+\dots+\Lambda^{k},&k\ \text{odd},\end{cases}$$
and optimal multipliers $\omega=(\omega_{P-2},\omega_{P-1},\omega_P)$, $w^\star=\omega/V_S$, are

* $k=2q$ even: $\omega=\big((\alpha+\beta)\beta,\ 0,\ (\alpha+\beta)\alpha\big)$ with $\beta=\sum_{j=1}^{q}\Lambda^{2j}$, $\alpha=1+\beta$;
* $k=2q-1$ odd: $\omega=\big(T(2T-\Lambda),\ \Lambda^{k+1},\ 1-\Lambda^{k+1}+T(2T+\Lambda)\big)$, equivalently (cancellation-free)
  $\omega=\big(\Lambda^2\sigma_q(2\sigma_q-1),\ \Lambda^{2q},\ \sigma_q+2\Lambda^2\sigma_q^2\big)$.

For $k=1$: $V_S=1+4\Lambda^2$, $w^\star=\dfrac{(\Lambda^2,\ \Lambda^2,\ 1+2\Lambda^2)}{1+4\Lambda^2}$.
For $P=3$ these are the global optima: $V^\star(\Lambda,3,k)=V_S(\Lambda,k)$.
Moreover a **single** similarity map (independent of $k$) is extremal for all $k$ simultaneously.

*Proof — upper bound, even $k$.* Thm B4(1) with $s=2$, $l=P$ and Thm B1(4) for $\Phi^2$.

*Proof — upper bound, $k=1$.* Write $(u_1,u_2,u_3,u_4)$ for $(u_{P-2},u_{P-1},u_P,u_{P+1})$ and $\mu:=\frac{1+\Lambda^2}{2\Lambda^2}$.
The following is an identity in arbitrary vectors (expand both sides; symbolic check in `f1b_verify_certificate_symbolic.py`):
$$\Lambda^2|u_1|^2+\Lambda^2|u_2|^2+(1+2\Lambda^2)|u_3|^2-|u_4|^2
=\tfrac{\Lambda^2}{2}|u_1+u_3|^2+\tfrac{1}{2\Lambda^2}\big|u_4-\Lambda^2u_2-(1+\Lambda^2)u_3\big|^2
+\tfrac12\big(\Lambda^2|u_1-u_3|^2-|u_2-u_4|^2\big)+\mu\big(\Lambda^2|u_2-u_3|^2-|u_3-u_4|^2\big).$$
The two brackets are $\ge0$ by $(L_{13})$ and $(L_{23})$; hence $d_{P+1}^2\le\Lambda^2d_{P-2}^2+\Lambda^2d_{P-1}^2+(1+2\Lambda^2)d_P^2$.
In SDP terms: $\lambda_{13}=\tfrac12$, $\lambda_{23}=\mu$, slack matrix of rank 2.

*Proof — upper bound, odd $k=2q-1\ge3$.* Put
$y_0=u_{P-2},\ x_1=u_{P-1},\ y_1=u_P,\ y=u_{P+k-1},\ z=u_{P+k}$, $\sigma=\sigma_q$, $\pi=\Lambda^{2q}=1-\sigma(1-\Lambda^2)$, $T=\Lambda\sigma$.
Four consequences of Lemma 1.1 and the triangle inequality:

* (a) $|z-x_1|\le T\,|y_1-y_0|$ (telescope in strides of 2: $|u_{P-1+2j}-u_{P-3+2j}|\le\Lambda^{2j-1}|u_P-u_{P-2}|$, $j=1..q$);
* (b) $|y-y_1|\le(\sigma-1)\,|y_1-y_0|$ ($|u_{P+2j}-u_{P+2j-2}|\le\Lambda^{2j}|u_P-u_{P-2}|$, $j=1..q-1$);
* (c) $|z-y|\le\Lambda^{k}\,|y_1-x_1|$;
* (d) $|z-y_1|\le\Lambda\,|y-x_1|$.

With the positive multipliers
$$\alpha=\frac{\pi+\Lambda^2(2\sigma-1)}{4\Lambda^2\sigma},\qquad\beta=\frac{\sigma(1+\Lambda^2)}{4(\sigma-1)},\qquad\gamma=\frac{1+\Lambda^2}{4\pi},\qquad\eta=\frac{1+\Lambda^2}{4\Lambda^2},$$
and $r_y:=y-(2\sigma-1)y_1$, $r_z:=z-\pi x_1-\sigma(1+\Lambda^2)y_1$, the following is an identity in arbitrary vectors
(verified symbolically with $\sigma$ a free symbol, i.e. for all $q$ at once, and in exact rational arithmetic in the tests):
$$\begin{aligned}
\omega_1|y_0|^2+\omega_2|x_1|^2+\omega_3|y_1|^2-|z|^2={}&\tfrac{\Lambda^2\sigma(2\sigma-1)}{2}\,|y_0+y_1|^2
+\tfrac{\Lambda^2\sigma(1+\Lambda^2)}{4(\sigma-1)\pi}\,\Big|r_y-\tfrac{\sigma-1}{\Lambda^2\sigma}r_z\Big|^2+\tfrac{1}{2\Lambda^2\sigma}\,|r_z|^2\\
&+\alpha\big(T^2|y_1-y_0|^2-|z-x_1|^2\big)+\beta\big((\sigma-1)^2|y_1-y_0|^2-|y-y_1|^2\big)\\
&+\gamma\big(\Lambda^{2k}|y_1-x_1|^2-|z-y|^2\big)+\eta\big(\Lambda^2|y-x_1|^2-|z-y_1|^2\big),
\end{aligned}$$
with $\omega=(T(2T-\Lambda),\pi,1-\pi+T(2T+\Lambda))$. All coefficients are positive for $\Lambda>0$, $q\ge2$ ($\sigma>1$, $\pi>0$), the last
four brackets are $\ge0$ by (a)–(d). Hence $d_{P+k}^2\le\omega_1d_{P-2}^2+\omega_2d_{P-1}^2+\omega_3d_P^2$ and
$\sum\omega_l=1+4T^2$. (For $q=1$ this degenerates to the $k=1$ identity: $y=y_1$, (b) is void, (c)=(d), $\gamma+\eta=\mu$.)
How it was found: the SDP optimum has a rank-2 primal; numerically the certificate can be supported on 5 points and the 4
aggregated constraints (a)–(d) (`explore/explore11.py`, `explore12.py`); the multipliers follow from the complementarity
conditions (`explore/explore13.py`).

*Proof — lower bound (all $k$).* In $\mathbb R^2$, $y^\star=0$, let $c=\frac{1-\Lambda^2}{1+\Lambda^2}$, $s=\frac{2\Lambda}{1+\Lambda^2}$,
$f_1=\frac{(1,\Lambda)}{\sqrt{1+\Lambda^2}}$, $f_2=\frac{(\Lambda,-1)}{\sqrt{1+\Lambda^2}}$, $M=f_1f_2^{\!\top}+f_2f_1^{\!\top}$ (a reflection),
$$\Phi(x)=\Lambda Mx+t,\qquad u_{P-2}=(-1,0),\quad u_{P-1}=(c,s),\quad t=u_{P-1}-\Lambda Mu_{P-2}.$$
$\Phi$ is a similarity of ratio $\Lambda$ (so every $(L_{ij})$ holds with equality, globally — no extension theorem needed) and a
bijection (so $u_{P-3},\dots,u_0$ exist). One checks $u_P=(1,0)$, $\Phi^2(x)=\Lambda^2x+(1+\Lambda^2)u_P$, hence for $k=2q-1$:
$u_{P+k}=\Lambda^{2q}u_{P-1}+\sigma_q(1+\Lambda^2)u_P$ with $|u_{P+k}|^2=1+4T^2$, and for $k=2q$:
$u_{P+k}=(2\sigma_{q+1}-1)u_P$, $|u_{P+k}|=1+2\sum_{j\le q}\Lambda^{2j}$. Since $d_{P-2}=d_{P-1}=d_P=1$, this configuration is
feasible for *every* $w$ supported on $S$, so $E_k(w)^2\ge V_S$. Geometrically the orbit is a staircase: consecutive
steps are orthogonal with lengths in ratio $\Lambda$ ($M$ swaps $f_1,f_2$); in the eigenbasis of $M$, $\Phi$ is a 1-D affine map of
slope $+\Lambda$ times a 1-D affine map of slope $-\Lambda$. $\square$

Tests: `test_f1b_three_depth_*`, `test_f1b_sdp_supnorm_value_matches_proven_closed_forms`.

#### 4.3 Corollary B3 (three depths strictly beat two — for every $\Lambda>0$)

For all $\Lambda>0$, $k\ge1$, $P\ge3$:
$$\min_{w\in\Delta_P}E_k(w)\ \le\ \varepsilon\sqrt{V_{\{P-2,P-1,P\}}}\ <\ \varepsilon(a+b)=\min_{\operatorname{supp}w\subseteq\{P-1,P\}}E_k(w).$$
*Proof.* Odd $k$: $T\le b$ gives $1+4T^2\le1+4b^2<(1+2b)^2$. Even $k$: $\sum_{j\le k/2}\Lambda^{2j}<\sum_{j\le k}\Lambda^j$. $\square$

This **refutes** the heuristic "no gain for $\Lambda\ge1$". Explicit counterexample: $\Lambda=1$, $P=3$, $k=1$,
$w=(0.2,0.2,0.6)$ gives $E_1(w)=\sqrt5\,\varepsilon\approx2.236\,\varepsilon$, whereas every two-depth weighting has
$E_1\ge3\varepsilon$; $\Lambda=1.5$: $\sqrt{10}\,\varepsilon$ versus $4\varepsilon$. (Why the two-depth extremal configuration is
excluded: equality in Thm B1 forces $u_{P-1}=-u_P$ and $u_{P+1}=(1+2\Lambda)u_P$, and then $(L_{P-2,P})$ demands
$d_{P-2}\ge1+2/\Lambda>1$.) Ratio for $k=1$: $\sqrt{1+4\Lambda^2}/(1+2\Lambda)$, minimal $=1/\sqrt2$ at $\Lambda=\tfrac12$,
$\to1$ as $\Lambda\to0$ or $\infty$. For $\Lambda=1$ and $k\to\infty$ the ratio tends to $\tfrac12$.

#### 4.4 General $(P,k)$: proven brackets and NUMERICAL optimum

Proven for all $(\Lambda,P,k)$: $L_{\rm aff}\le\sqrt{V^\star}\le U_{\rm win}$, where $U_{\rm win}$ is the best value of Thm B1/B5 applied
to $\Phi^s$ on any window $(l-s,l)$ or $(l-2s,l-s,l)$ with $l\le P$, $s\mid(P+k-l)$
(`f1b_closed_forms.py::window_upper`). They coincide exactly in the proven cases; for $P=4$, $k\in\{1,2,5\}$ the SDP value lies
strictly inside the bracket and no closed form was found (the extremal maps are *not* similarities there; the optimal Gram
matrices have rank $P-1$ and all $d_l=\varepsilon$).

**Table 1 (requested grid, $P\in\{3,4\}$; $\varepsilon=1$).** "ratio" $=E^\star/(a+b)$. The last two columns are the exact (SDP)
worst cases of the uniform and the terminal-heavy linear heuristic with their factor over the optimum. Terminal-only
weights have $E=\infty$ in every row (Thm B6). $P=2$ is the table of §3.

| Lam | P | k | E*/eps (SDP) | optimal weights w_1..w_P | two-depth optimum a+b | ratio | closed form (status) | uniform w | w_l ∝ l |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 3 | 1 | 1.41421 | (0.1250, 0.1250, 0.7500) | 2.00000 | 0.7071 | 1.41421 (PROVEN B5) | 1.7778 (×1.257) | 1.6003 (×1.132) |
| 0.8 | 3 | 1 | 1.88680 | (0.1798, 0.1798, 0.6404) | 2.60000 | 0.7257 | 1.88680 (PROVEN B5) | 2.2774 (×1.207) | 2.0902 (×1.108) |
| 0.9 | 3 | 1 | 2.05913 | (0.1910, 0.1910, 0.6179) | 2.80000 | 0.7354 | 2.05913 (PROVEN B5) | 2.4590 (×1.194) | 2.2676 (×1.101) |
| 1.0 | 3 | 1 | 2.23607 | (0.2000, 0.2000, 0.6000) | 3.00000 | 0.7454 | 2.23607 (PROVEN B5) | 2.6458 (×1.183) | 2.4495 (×1.095) |
| 1.1 | 3 | 1 | 2.41661 | (0.2072, 0.2072, 0.5856) | 3.20000 | 0.7552 | 2.41661 (PROVEN B5) | 2.8367 (×1.174) | 2.6348 (×1.090) |
| 1.5 | 3 | 1 | 3.16228 | (0.2250, 0.2250, 0.5500) | 4.00000 | 0.7906 | 3.16228 (PROVEN B5) | 3.6283 (×1.147) | 3.3971 (×1.074) |
| 0.5 | 3 | 2 | 1.50000 | (0.1667, 0.0000, 0.8333) | 2.50000 | 0.6000 | 1.50000 (PROVEN B4) | 1.9468 (×1.298) | 1.7892 (×1.193) |
| 0.8 | 3 | 2 | 2.28000 | (0.2807, 0.0000, 0.7193) | 3.88000 | 0.5876 | 2.28000 (PROVEN B4) | 2.9181 (×1.280) | 2.7989 (×1.228) |
| 0.9 | 3 | 2 | 2.62000 | (0.3092, 0.0000, 0.6908) | 4.42000 | 0.5928 | 2.62000 (PROVEN B4) | 3.3391 (×1.274) | 3.2337 (×1.234) |
| 1.0 | 3 | 2 | 3.00000 | (0.3333, 0.0000, 0.6667) | 5.00000 | 0.6000 | 3.00000 (PROVEN B4) | 3.8079 (×1.269) | 3.7148 (×1.238) |
| 1.1 | 3 | 2 | 3.42000 | (0.3538, 0.0000, 0.6462) | 5.62000 | 0.6085 | 3.42000 (PROVEN B4) | 4.3237 (×1.264) | 4.2412 (×1.240) |
| 1.5 | 3 | 2 | 5.50000 | (0.4091, 0.0000, 0.5909) | 8.50000 | 0.6471 | 5.50000 (PROVEN B4) | 6.8462 (×1.245) | 6.7808 (×1.233) |
| 0.5 | 3 | 3 | 1.60078 | (0.1829, 0.0244, 0.7927) | 2.75000 | 0.5821 | 1.60078 (PROVEN B5) | 2.0335 (×1.270) | 1.8875 (×1.179) |
| 0.8 | 3 | 3 | 2.80809 | (0.3035, 0.0519, 0.6446) | 4.90400 | 0.5726 | 2.80809 (PROVEN B5) | 3.4460 (×1.227) | 3.3882 (×1.207) |
| 0.9 | 3 | 3 | 3.40801 | (0.3307, 0.0565, 0.6128) | 5.87800 | 0.5798 | 3.40801 (PROVEN B5) | 4.1535 (×1.219) | 4.1339 (×1.213) |
| 1.0 | 3 | 3 | 4.12311 | (0.3529, 0.0588, 0.5882) | 7.00000 | 0.5890 | 4.12311 (PROVEN B5) | 5.0000 (×1.213) | 5.0200 (×1.218) |
| 1.1 | 3 | 3 | 4.96377 | (0.3712, 0.0594, 0.5694) | 8.28200 | 0.5993 | 4.96377 (PROVEN B5) | 5.9975 (×1.208) | 6.0571 (×1.220) |
| 1.5 | 3 | 3 | 9.80115 | (0.4187, 0.0527, 0.5286) | 15.25000 | 0.6427 | 9.80115 (PROVEN B5) | 11.7429 (×1.198) | 11.9389 (×1.218) |
| 0.5 | 3 | 5 | 1.65005 | (0.1958, 0.0057, 0.7984) | 2.93750 | 0.5617 | 1.65005 (PROVEN B5) | 2.0993 (×1.272) | 1.9625 (×1.189) |
| 0.8 | 3 | 5 | 3.42844 | (0.3459, 0.0223, 0.6318) | 6.37856 | 0.5375 | 3.42844 (PROVEN B5) | 4.2189 (×1.231) | 4.2536 (×1.241) |
| 0.9 | 3 | 5 | 4.55022 | (0.3794, 0.0257, 0.5950) | 8.37118 | 0.5436 | 4.55022 (PROVEN B5) | 5.5676 (×1.224) | 5.7000 (×1.253) |
| 1.0 | 3 | 5 | 6.08276 | (0.4054, 0.0270, 0.5676) | 11.00000 | 0.5530 | 6.08276 (PROVEN B5) | 7.4162 (×1.219) | 7.6681 (×1.261) |
| 1.1 | 3 | 5 | 8.14464 | (0.4254, 0.0267, 0.5478) | 14.43122 | 0.5644 | 8.14464 (PROVEN B5) | 9.9076 (×1.216) | 10.3016 (×1.265) |
| 1.5 | 3 | 5 | 24.95754 | (0.4692, 0.0183, 0.5125) | 40.56250 | 0.6153 | 24.95754 (PROVEN B5) | 30.1948 (×1.210) | 31.3762 (×1.257) |
| 0.5 | 4 | 1 | 1.20730 | (0.0720, 0.0401, 0.1317, 0.7562) | 2.00000 | 0.6037 | — (NUMERICAL; in [1.1429, 1.4142]) | 1.5715 (×1.302) | 1.4118 (×1.169) |
| 0.8 | 4 | 1 | 1.62315 | (0.1257, 0.0955, 0.1843, 0.5945) | 2.60000 | 0.6243 | — (NUMERICAL; in [1.4197, 1.8868]) | 2.0590 (×1.269) | 1.8733 (×1.154) |
| 0.9 | 4 | 1 | 1.79280 | (0.1330, 0.1116, 0.1910, 0.5644) | 2.80000 | 0.6403 | — (NUMERICAL; in [1.5380, 2.0591]) | 2.2494 (×1.255) | 2.0511 (×1.144) |
| 1.0 | 4 | 1 | 1.97198 | (0.1365, 0.1247, 0.1967, 0.5421) | 3.00000 | 0.6573 | — (NUMERICAL; in [1.6667, 2.2361]) | 2.4495 (×1.242) | 2.2361 (×1.134) |
| 1.1 | 4 | 1 | 2.15814 | (0.1372, 0.1349, 0.2019, 0.5260) | 3.20000 | 0.6744 | — (NUMERICAL; in [1.8042, 2.4166]) | 2.6571 (×1.231) | 2.4262 (×1.124) |
| 1.5 | 4 | 1 | 2.93990 | (0.1292, 0.1522, 0.2211, 0.4975) | 4.00000 | 0.7350 | — (NUMERICAL; in [2.4211, 3.1623]) | 3.5339 (×1.202) | 3.2164 (×1.094) |
| 0.5 | 4 | 2 | 1.24214 | (0.0891, 0.0312, 0.0279, 0.8518) | 2.50000 | 0.4969 | — (NUMERICAL; in [1.2143, 1.5000]) | 1.6445 (×1.324) | 1.4979 (×1.206) |
| 0.8 | 4 | 2 | 1.88006 | (0.1895, 0.0720, 0.0756, 0.6629) | 3.88000 | 0.4846 | — (NUMERICAL; in [1.7554, 2.2800]) | 2.4611 (×1.309) | 2.3341 (×1.242) |
| 0.9 | 4 | 2 | 2.18860 | (0.2129, 0.0810, 0.0844, 0.6216) | 4.42000 | 0.4952 | — (NUMERICAL; in [2.0222, 2.6200]) | 2.8456 (×1.300) | 2.7225 (×1.244) |
| 1.0 | 4 | 2 | 2.54274 | (0.2315, 0.0884, 0.0893, 0.5908) | 5.00000 | 0.5085 | — (NUMERICAL; in [2.3333, 3.0000]) | 3.2863 (×1.292) | 3.1623 (×1.244) |
| 1.1 | 4 | 2 | 2.94119 | (0.2463, 0.0945, 0.0911, 0.5682) | 5.62000 | 0.5233 | — (NUMERICAL; in [2.6889, 3.4200]) | 3.7825 (×1.286) | 3.6515 (×1.242) |
| 1.5 | 4 | 2 | 4.96169 | (0.2802, 0.1134, 0.0826, 0.5238) | 8.50000 | 0.5837 | — (NUMERICAL; in [4.5526, 5.5000]) | 6.2997 (×1.270) | 6.0738 (×1.224) |
| 0.5 | 4 | 3 | 1.25000 | (0.1000, 0.0000, 0.0000, 0.9000) | 2.75000 | 0.4545 | 1.25000 (PROVEN B4) | 1.6817 (×1.345) | 1.5426 (×1.234) |
| 0.8 | 4 | 3 | 2.02400 | (0.2530, 0.0000, 0.0000, 0.7470) | 4.90400 | 0.4127 | 2.02400 (PROVEN B4) | 2.7931 (×1.380) | 2.7196 (×1.344) |
| 0.9 | 4 | 3 | 2.45800 | (0.2966, 0.0000, 0.0000, 0.7034) | 5.87800 | 0.4182 | 2.45800 (PROVEN B4) | 3.3988 (×1.383) | 3.3520 (×1.364) |
| 1.0 | 4 | 3 | 3.00000 | (0.3333, 0.0000, 0.0000, 0.6667) | 7.00000 | 0.4286 | 3.00000 (PROVEN B4) | 4.1473 (×1.382) | 4.1231 (×1.374) |
| 1.1 | 4 | 3 | 3.66200 | (0.3635, 0.0000, 0.0000, 0.6365) | 8.28200 | 0.4422 | 3.66200 (PROVEN B4) | 5.0526 (×1.380) | 5.0436 (×1.377) |
| 1.5 | 4 | 3 | 7.75000 | (0.4355, 0.0000, 0.0000, 0.5645) | 15.25000 | 0.5082 | 7.75000 (PROVEN B4) | 10.5130 (×1.357) | 10.4397 (×1.347) |
| 0.5 | 4 | 5 | 1.27998 | (0.1082, 0.0048, 0.0005, 0.8865) | 2.93750 | 0.4357 | — (NUMERICAL; in [1.2768, 1.6500]) | 1.7100 (×1.336) | 1.5768 (×1.232) |
| 0.8 | 4 | 5 | 2.45772 | (0.2815, 0.0232, 0.0199, 0.6755) | 6.37856 | 0.3853 | — (NUMERICAL; in [2.4108, 3.4284]) | 3.2813 (×1.335) | 3.2895 (×1.338) |
| 0.9 | 4 | 5 | 3.28106 | (0.3257, 0.0290, 0.0237, 0.6216) | 8.37118 | 0.3919 | — (NUMERICAL; in [3.2032, 4.5502]) | 4.3635 (×1.330) | 4.4539 (×1.357) |
| 1.0 | 4 | 5 | 4.44812 | (0.3618, 0.0287, 0.0286, 0.5809) | 11.00000 | 0.4044 | — (NUMERICAL; in [4.3333, 6.0828]) | 5.8992 (×1.326) | 6.0828 (×1.367) |
| 1.1 | 4 | 5 | 6.06506 | (0.3899, 0.0269, 0.0300, 0.5532) | 14.43122 | 0.4203 | — (NUMERICAL; in [5.9099, 8.1446]) | 8.0292 (×1.324) | 8.3106 (×1.370) |
| 1.5 | 4 | 5 | 20.05659 | (0.4524, 0.0176, 0.0197, 0.5104) | 40.56250 | 0.4945 | — (NUMERICAL; in [19.7401, 24.9575]) | 26.4051 (×1.317) | 26.9132 (×1.342) |

Observations (NUMERICAL unless covered by a theorem):
* the SDP reproduces every proven closed form to $\le10^{-7}$ relative error, and the joint dual equals the sup-norm primal to $\le10^{-7}$;
* the optimal weights are **not** geometric and not even monotone in depth: the last depth carries $50$–$90\,\%$; for
  $k\ge2$ the *first* depth carries more than the middle ones (U-shape; 12 of the 18 non-commensurate $P=4$ rows), for $k=1$
  the dip is at depth 2; exact zeros occur in the commensurate cases;
* both heuristics are within a factor $1.00$–$1.38$ of the optimum and, for $P\ge3$, far better than the *optimal* two-depth
  weighting (e.g. $\Lambda=1,P=4,k=3$: uniform $4.15$, linear $4.12$, optimum $3$, best two-depth $7$).

**Table 2 (larger $P$; evidence for the gcd-reduction conjecture C1).**

| Lam | P | k | V* (SDP) | optimal weights | g = gcd(P-1,k) | V*(Lam^g, 1+(P-1)/g, k/g) | rel. diff |
|---|---|---|---|---|---|---|---|
| 0.5 | 5 | 1 | 1.226397 | (0.042, 0.019, 0.030, 0.131, 0.778) | 1 | — | — |
| 1.0 | 5 | 1 | 3.382778 | (0.102, 0.086, 0.113, 0.209, 0.489) | 1 | — | — |
| 1.5 | 5 | 1 | 8.194131 | (0.073, 0.091, 0.135, 0.235, 0.466) | 1 | — | — |
| 0.5 | 5 | 2 | 1.250000 | (0.050, 0.000, 0.050, 0.000, 0.900) | 2 | 1.250000 | 1.6e-08 |
| 1.0 | 5 | 2 | 5.000000 | (0.200, 0.000, 0.200, 0.000, 0.600) | 2 | 5.000000 | 1.9e-09 |
| 1.5 | 5 | 2 | 21.250000 | (0.238, 0.000, 0.238, 0.000, 0.524) | 2 | 21.250000 | 1.7e-09 |
| 0.5 | 5 | 3 | 1.264252 | (0.053, 0.008, 0.002, 0.018, 0.919) | 1 | — | — |
| 1.0 | 5 | 3 | 7.197239 | (0.243, 0.073, 0.020, 0.076, 0.588) | 1 | — | — |
| 1.5 | 5 | 3 | 54.128003 | (0.312, 0.104, 0.014, 0.060, 0.510) | 1 | — | — |
| 0.5 | 5 | 4 | 1.265625 | (0.056, 0.000, 0.000, 0.000, 0.944) | 4 | 1.265625 | 8.8e-09 |
| 1.0 | 5 | 4 | 9.000000 | (0.333, 0.000, 0.000, 0.000, 0.667) | 4 | 9.000000 | 5.4e-09 |
| 1.5 | 5 | 4 | 123.765625 | (0.455, 0.000, 0.000, 0.000, 0.545) | 4 | 123.765625 | 2.4e-09 |
| 0.5 | 6 | 1 | 1.113996 | (0.023, 0.011, 0.007, 0.030, 0.124, 0.805) | 1 | — | — |
| 1.0 | 6 | 1 | 3.095196 | (0.081, 0.064, 0.073, 0.124, 0.213, 0.445) | 1 | — | — |
| 1.5 | 6 | 1 | 8.015601 | (0.040, 0.053, 0.081, 0.136, 0.241, 0.449) | 1 | — | — |
| 0.5 | 7 | 2 | 1.061350 | (0.014, 0.000, 0.007, 0.000, 0.041, 0.000, 0.938) | 2 | 1.061350 | 1.8e-07 |
| 1.0 | 7 | 2 | 3.888695 | (0.136, 0.000, 0.125, 0.000, 0.197, 0.000, 0.542) | 2 | 3.888695 | 2.4e-09 |
| 1.5 | 7 | 2 | 19.779103 | (0.115, 0.000, 0.154, 0.000, 0.238, 0.000, 0.493) | 2 | 19.779103 | 2.0e-10 |
| 0.5 | 7 | 3 | 1.062500 | (0.015, 0.000, 0.000, 0.015, 0.000, 0.000, 0.971) | 3 | 1.062500 | 6.9e-08 |
| 1.0 | 7 | 3 | 5.000000 | (0.200, 0.000, 0.000, 0.200, 0.000, 0.000, 0.600) | 3 | 5.000000 | 3.6e-09 |
| 1.5 | 7 | 3 | 46.562500 | (0.245, 0.000, 0.000, 0.245, 0.000, 0.000, 0.511) | 3 | 46.562500 | 8.4e-09 |
| 0.5 | 5 | 6 | 1.282227 | (0.058, 0.000, 0.003, 0.000, 0.939) | 2 | 1.282227 | 2.8e-07 |
| 1.0 | 5 | 6 | 17.000000 | (0.353, 0.000, 0.059, 0.000, 0.588) | 2 | 17.000000 | 4.3e-09 |
| 1.5 | 5 | 6 | 745.266575 | (0.458, 0.000, 0.034, 0.000, 0.507) | 2 | 745.266602 | 3.5e-08 |

#### 4.5 Does an a-priori bound $d_0\le D$ change the optimum?

With the bound, the joint problem is the same SDP with one extra multiplier $\varsigma$ (it is the sup-norm problem with the extra
constraint $d_0\le D$). *Proven sufficient condition for irrelevance:* if an extremal configuration extends backwards with
$|u_0|\le D$, the optimum is unchanged. For $P=2$ (affine orbit of Thm B1) this is $D\ge(1+2/\Lambda)\varepsilon$; for $P=3$
(the similarity of Thm B5, $u_0=\Phi^{-1}(u_1)$) it is $D\ge\varepsilon\sqrt{(3+\Lambda^2)^2+4/\Lambda^2}\,/(1+\Lambda^2)$
($4.12\varepsilon$, $2.24\varepsilon$, $1.67\varepsilon$ at $\Lambda=0.5,1,1.5$). NUMERICAL table of $E^\star_D/E^\star_\infty$ (consistent with
these thresholds being sharp for $k=1$):

| Lam | P | k | D/eps=1 | 2 | 5 | 20 |
|---|---|---|---|---|---|---|
| 0.5 | 2 | 1 | 0.7071 | 0.7906 | 1.0000 | 1.0000 |
| 1.0 | 2 | 1 | 0.7454 | 0.8819 | 1.0000 | 1.0000 |
| 1.5 | 2 | 1 | 0.7906 | 0.9520 | 1.0000 | 1.0000 |
| 0.5 | 3 | 1 | 0.8537 | 0.9109 | 1.0000 | 1.0000 |
| 1.0 | 3 | 1 | 0.8819 | 0.9854 | 1.0000 | 1.0000 |
| 1.5 | 3 | 1 | 0.9297 | 1.0000 | 1.0000 | 1.0000 |
| 0.5 | 3 | 2 | 0.8281 | 0.8981 | 1.0000 | 1.0000 |
| 1.0 | 3 | 2 | 0.8476 | 1.0000 | 1.0000 | 1.0000 |
| 1.5 | 3 | 2 | 0.9021 | 1.0000 | 1.0000 | 1.0000 |
| 0.5 | 4 | 1 | 0.9173 | 0.9528 | 1.0000 | 1.0000 |
| 1.0 | 4 | 1 | 0.9327 | 1.0000 | 1.0000 | 1.0000 |
| 1.5 | 4 | 1 | 0.9737 | 1.0000 | 1.0000 | 1.0000 |

So $D$ only matters when $D\lesssim$ a few $\varepsilon$ (then depth $0$ acts as an extra supervised depth); in the regime
$D\gg\varepsilon$ of interest it is irrelevant for any weighting with at least two supervised depths, in sharp contrast to
terminal-only supervision (§5).

#### 4.6 Robustness in the evaluation depth $k$

**Proposition B7 (gcd obstruction; proven).** Let $\Lambda\ge1$, $S=\operatorname{supp}w$, $l_{\max}=\max S$ and
$g_S:=\gcd\{l-l':l,l'\in S\}$ ($g_S:=0$ if $|S|=1$). If $g_S\nmid(P+k-l_{\max})$, then $E_k(w)=\infty$.

*Proof.* Take $m=g_S\ge2$ (any $m\ge2$ with $m\nmid P+k-l_{\max}$ if $|S|=1$) and let $\Phi$ be the planar rotation by $2\pi/m$
about a centre $c$ with $|c-y^\star|=R$; choose the orbit with $u_{l_{\max}}=y^\star$. Then $u_l=y^\star$ for all $l\in S$ (zero
loss) while $d_{P+k}=2R\,|\sin(\pi(P+k-l_{\max})/m)|\to\infty$ as $R\to\infty$. An isometry is $\Lambda$-Lipschitz for $\Lambda\ge1$. $\square$

Hence the sparse optimal weights of Thm B4(4)/B5(even $k$) are *fragile*: optimal for their own $k$, infinitely bad for
other $k$ when $\Lambda\ge1$. Cross-evaluation (NUMERICAL, regret $E_{k'}(w)/E^\star_{k'}$):

| Lam | P | weights designed for | w | regret E_k(w)/E_k* at k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|---|---|
| 0.8 | 3 | k=1 | (0.180, 0.180, 0.640) | 1.000 | 1.116 | 1.103 | 1.145 |
| 0.8 | 3 | k=2 | (0.281, 0.000, 0.719) | 4.140 | 1.000 | 2.380 | 1.008 |
| 0.8 | 3 | k=3 | (0.303, 0.052, 0.645) | 1.730 | 1.030 | 1.000 | 1.028 |
| 0.8 | 3 | k=4 | (0.339, 0.000, 0.661) | 3.998 | 1.007 | 2.305 | 1.000 |
| 0.8 | 3 | uniform | (0.333, 0.333, 0.333) | 1.207 | 1.280 | 1.227 | 1.250 |
| 0.8 | 3 | linear | (0.167, 0.333, 0.500) | 1.108 | 1.228 | 1.207 | 1.248 |
| 0.8 | 4 | k=1 | (0.126, 0.095, 0.184, 0.595) | 1.000 | 1.079 | 1.174 | 1.155 |
| 0.8 | 4 | k=2 | (0.190, 0.072, 0.076, 0.663) | 1.246 | 1.000 | 1.075 | 1.050 |
| 0.8 | 4 | k=3 | (0.253, 0.000, 0.000, 0.747) | 2.740 | 2.221 | 1.000 | 1.649 |
| 0.8 | 4 | k=4 | (0.265, 0.021, 0.047, 0.668) | 1.638 | 1.312 | 1.031 | 1.000 |
| 0.8 | 4 | uniform | (0.250, 0.250, 0.250, 0.250) | 1.269 | 1.309 | 1.380 | 1.329 |
| 0.8 | 4 | linear | (0.100, 0.200, 0.300, 0.400) | 1.154 | 1.242 | 1.344 | 1.317 |
| 1.0 | 3 | k=1 | (0.200, 0.200, 0.600) | 1.000 | 1.133 | 1.118 | 1.167 |
| 1.0 | 3 | k=2 | (0.333, 0.000, 0.667) | inf | 1.000 | inf | 1.010 |
| 1.0 | 3 | k=3 | (0.353, 0.059, 0.588) | 1.844 | 1.034 | 1.000 | 1.032 |
| 1.0 | 3 | k=4 | (0.400, 0.000, 0.600) | inf | 1.009 | inf | 1.000 |
| 1.0 | 3 | uniform | (0.333, 0.333, 0.333) | 1.183 | 1.269 | 1.213 | 1.241 |
| 1.0 | 3 | linear | (0.167, 0.333, 0.500) | 1.095 | 1.238 | 1.218 | 1.268 |
| 1.0 | 4 | k=1 | (0.136, 0.125, 0.197, 0.542) | 1.000 | 1.101 | 1.223 | 1.197 |
| 1.0 | 4 | k=2 | (0.232, 0.088, 0.089, 0.591) | 1.292 | 1.000 | 1.094 | 1.062 |
| 1.0 | 4 | k=3 | (0.333, 0.000, 0.000, 0.667) | inf | inf | 1.000 | inf |
| 1.0 | 4 | k=4 | (0.334, 0.037, 0.045, 0.584) | 1.841 | 1.420 | 1.040 | 1.000 |
| 1.0 | 4 | uniform | (0.250, 0.250, 0.250, 0.250) | 1.242 | 1.292 | 1.382 | 1.318 |
| 1.0 | 4 | linear | (0.100, 0.200, 0.300, 0.400) | 1.134 | 1.244 | 1.374 | 1.339 |
| 1.2 | 3 | k=1 | (0.213, 0.213, 0.574) | 1.000 | 1.142 | 1.126 | 1.175 |
| 1.2 | 3 | k=2 | (0.371, 0.000, 0.629) | inf | 1.000 | inf | 1.009 |
| 1.2 | 3 | k=3 | (0.386, 0.059, 0.555) | 1.818 | 1.034 | 1.000 | 1.032 |
| 1.2 | 3 | k=4 | (0.438, 0.000, 0.562) | inf | 1.009 | inf | 1.000 |
| 1.2 | 3 | uniform | (0.333, 0.333, 0.333) | 1.166 | 1.259 | 1.205 | 1.234 |
| 1.2 | 3 | linear | (0.167, 0.333, 0.500) | 1.086 | 1.240 | 1.221 | 1.272 |
| 1.2 | 4 | k=1 | (0.136, 0.143, 0.207, 0.515) | 1.000 | 1.118 | 1.249 | 1.222 |
| 1.2 | 4 | k=2 | (0.258, 0.100, 0.091, 0.552) | 1.288 | 1.000 | 1.100 | 1.068 |
| 1.2 | 4 | k=3 | (0.388, 0.000, 0.000, 0.612) | inf | inf | 1.000 | inf |
| 1.2 | 4 | k=4 | (0.378, 0.043, 0.038, 0.541) | 1.816 | 1.405 | 1.039 | 1.000 |
| 1.2 | 4 | uniform | (0.250, 0.250, 0.250, 0.250) | 1.222 | 1.281 | 1.375 | 1.313 |
| 1.2 | 4 | linear | (0.100, 0.200, 0.300, 0.400) | 1.115 | 1.238 | 1.374 | 1.340 |

**Robust multi-$k$ design is one SDP.** For fixed $w$ the dual of the $k$-th adversary is monotone in $\tau$, so
$$\min_{w}\max_{k\in K}\frac{E_k(w)^2}{V^\star_k}=\min\Big\{\textstyle\sum_l\hat w_l:\ \operatorname{Diag}(V^\star_k\hat w)+\sum_{i<j}\lambda^{(k)}_{ij}B^{(k)}_{ij}-e_{P+k}e_{P+k}^{\!\top}\succeq0\ \ \forall k\in K,\ \hat w,\lambda^{(k)}\ge0\Big\},\qquad w=\hat w/\textstyle\sum_l\hat w_l$$
(`f1b_robust_k.py`; the regrets are re-computed independently with the primal adversary). NUMERICAL results:

| P | Lam | K | minimax regret max_k E_k(w)/E_k* | robust weights w |
|---|---|---|---|---|
| 3 | 0.8 | 1..4 | 1.0857 | (0.2710, 0.1508, 0.5782) |
| 3 | 0.8 | 1..8 | 1.0880 | (0.2861, 0.1502, 0.5637) |
| 3 | 1.0 | 1..4 | 1.0972 | (0.3058, 0.1661, 0.5281) |
| 3 | 1.0 | 1..8 | 1.1003 | (0.3246, 0.1652, 0.5102) |
| 3 | 1.2 | 1..4 | 1.1015 | (0.3259, 0.1742, 0.4999) |
| 3 | 1.2 | 1..8 | 1.1042 | (0.3429, 0.1734, 0.4837) |
| 4 | 0.8 | 1..4 | 1.1041 | (0.2113, 0.0860, 0.1246, 0.5781) |
| 4 | 0.8 | 1..8 | 1.1056 | (0.2344, 0.0874, 0.1230, 0.5552) |
| 4 | 1.0 | 1..4 | 1.1290 | (0.2475, 0.1198, 0.1226, 0.5101) |
| 4 | 1.0 | 1..8 | 1.1307 | (0.2729, 0.1254, 0.1164, 0.4852) |
| 4 | 1.2 | 1..4 | 1.1373 | (0.2625, 0.1392, 0.1213, 0.4770) |
| 4 | 1.2 | 1..8 | 1.1389 | (0.2861, 0.1473, 0.1142, 0.4525) |

Practical reading: for an unknown evaluation depth use weights of the shape $(\approx0.3,\ \approx0.17,\ \approx0.5)$ on the last
three depths (or simply the $k=1$-optimal weights: regret $\le1.18$ for $P=3$ and $\le1.25$ for $P=4$ on $k\le4$); never use
first-and-last-only when $k$ is not fixed.

---

### 5. W2 — terminal-only supervision ($w_P=1$)

#### Theorem B6

(a) **No bound on $d_0$ (proven):** $E_k=\infty$ for every $\Lambda>0$, $P$, $k$.

(b) **With $d_0\le D$** (constraints $d_P\le\varepsilon$, $d_0\le D$):

1. (proven, all $\Lambda>0$) If $P\mid k$: $E_k=\varepsilon+(D+\varepsilon)\sum_{j=1}^{k/P}\Lambda^{jP}$.
2. (proven) If $\Lambda\ge1$ and $P\nmid k$: $E_k=\infty$ — **the bound $D$ does not help**.
3. (proven, $\Lambda<1$) $E_{\rm sim}\le E_k\le\varepsilon+\dfrac{\Lambda^P(1+\Lambda^k)}{1-\Lambda^P}(D+\varepsilon)$, where
   $$E_{\rm sim}:=\max_{|\zeta|=\Lambda}\ \frac{\varepsilon\,|\zeta^{P+k}-1|+D\,\Lambda^P|\zeta^{k}-1|}{|\zeta^{P}-1|}.\tag{2.4}$$
4. (proven, $\Lambda<1$) If $P/\gcd(P,k)$ is even, both bounds coincide:
   $E_k=\varepsilon+\dfrac{\Lambda^P(1+\Lambda^k)}{1-\Lambda^P}(D+\varepsilon)$ (e.g. $P=2$, $k$ odd: $\varepsilon+\Lambda^2(D+\varepsilon)/(1-\Lambda)$ for $k=1$).
5. (**NUMERICAL conjecture C2**) $E_k=E_{\rm sim}$ for all $\Lambda<1$ (remaining case $P/\gcd(P,k)$ odd $\ge3$).

*Proof.* (a) In Thm B1(2) take $d_P=\varepsilon$ and $d_{P-1}=R\to\infty$: $d_{P+k}=a\varepsilon+bR$.
(b1) Upper: $|u_{(j+1)P}-u_{jP}|\le\Lambda^{jP}|u_P-u_0|\le\Lambda^{jP}(D+\varepsilon)$ and the triangle inequality. Lower: the 1-D affine
map of slope $\Lambda$ with $u_0=-D$, $u_P=\varepsilon$.
(b2) Prop B7 with $S=\{0,P\}$: rotation of order $P$ about a far centre, $u_0=u_P=y^\star$.
(b3, upper) $\Phi$ is a contraction of the complete space $H$; let $c$ be its fixed point, $r=|u_0-c|$, so $|u_l-c|\le\Lambda^lr$.
$r\le|u_0-u_P|+|u_P-c|\le(D+\varepsilon)+\Lambda^Pr$ gives $r\le\frac{D+\varepsilon}{1-\Lambda^P}$, and
$d_{P+k}\le d_P+|u_P-c|+|c-u_{P+k}|\le\varepsilon+(\Lambda^P+\Lambda^{P+k})r$.
(b3, lower) In $\mathbb C\cong\mathbb R^2$ let $\Phi(z)=c+\zeta(z-c)$, $|\zeta|=\Lambda$ (a similarity), $u_l=c+\zeta^ls$. Then
$u_{P+k}=(1+R)u_P-Ru_0$ with $R=\frac{\zeta^P(\zeta^k-1)}{\zeta^P-1}$, $1+R=\frac{\zeta^{P+k}-1}{\zeta^P-1}$. Choose $u_P=\varepsilon$,
$u_0=-De^{i\varphi}$ with $\varphi=\arg\frac{1+R}{R}$ (and $s=\frac{u_P-u_0}{\zeta^P-1}$, $c=u_0-s$): $|u_{P+k}|=\varepsilon|1+R|+D|R|$.
(b4) $\zeta=\Lambda e^{i\pi/g}$, $g=\gcd(P,k)$: $\zeta^P=\Lambda^P$, $\zeta^k=-\Lambda^k$ (as $k/g$ is odd), and (2.4) equals the upper bound. $\square$

Remarks. (i) (2.4) contains (b1) ($\zeta=\Lambda$) and (b4). (ii) An earlier, more naive form of the conjecture —
$\max_\zeta|\varepsilon+(D+\varepsilon)R(\zeta)|$, i.e. $u_0$ and $u_P$ antipodal — was **killed** by the SDP (relative gap up to
$3\cdot10^{-3}$, `explore/explore15.py`); the phase of $u_0$ must be optimised. (iii) For $\Lambda\uparrow1$ with $P\nmid k$ the
value blows up like $(D+\varepsilon)/(1-\Lambda)$ times a constant: terminal-only training of a near-isometry gives essentially
no extrapolation guarantee, however small $\varepsilon$ is.

**Table 3 (NUMERICAL vs proven; $D=10\varepsilon$).**

| Lam | P | k | E (SDP), D=10 eps | proven closed form | similarity formula (2.4) | status |
|---|---|---|---|---|---|---|
| 0.5 | 2 | 1 | 6.50000 | 6.50000 | 6.50000 | P/gcd even, Lam<1 |
| 0.8 | 2 | 1 | 36.20000 | 36.20000 | 36.20000 | P/gcd even, Lam<1 |
| 0.9 | 2 | 1 | 90.10000 | 90.10000 | 90.10000 | P/gcd even, Lam<1 |
| 1.0 | 2 | 1 | inf (unbounded_inaccurate) | inf | — | Lam>=1, P does not divide k |
| 1.1 | 2 | 1 | inf (unbounded_inaccurate) | inf | — | Lam>=1, P does not divide k |
| 0.5 | 2 | 2 | 3.75000 | 3.75000 | 3.75000 | P|k (all Lam) |
| 0.8 | 2 | 2 | 8.04000 | 8.04000 | 8.04000 | P|k (all Lam) |
| 0.9 | 2 | 2 | 9.91000 | 9.91000 | 9.91000 | P|k (all Lam) |
| 1.0 | 2 | 2 | 12.00000 | 12.00000 | — | P|k (all Lam) |
| 1.1 | 2 | 2 | 14.31000 | 14.31000 | — | P|k (all Lam) |
| 0.5 | 2 | 3 | 5.12500 | 5.12500 | 5.12500 | P/gcd even, Lam<1 |
| 0.8 | 2 | 3 | 30.56799 | 30.56800 | 30.56800 | P/gcd even, Lam<1 |
| 0.9 | 2 | 3 | 82.08089 | 82.08100 | 82.08100 | P/gcd even, Lam<1 |
| 1.0 | 2 | 3 | inf (unbounded_inaccurate) | inf | — | Lam>=1, P does not divide k |
| 1.1 | 2 | 3 | inf (solver_error) | inf | — | Lam>=1, P does not divide k |
| 0.5 | 2 | 5 | 4.78125 | 4.78125 | 4.78125 | P/gcd even, Lam<1 |
| 0.8 | 2 | 5 | 26.96352 | 26.96352 | 26.96352 | P/gcd even, Lam<1 |
| 0.9 | 2 | 5 | 75.58555 | 75.58561 | 75.58561 | P/gcd even, Lam<1 |
| 1.0 | 2 | 5 | inf (unbounded_inaccurate) | inf | — | Lam>=1, P does not divide k |
| 1.1 | 2 | 5 | inf (unbounded_inaccurate) | inf | — | Lam>=1, P does not divide k |
| 0.5 | 3 | 1 | 3.11450 | — | 3.11450 | P/gcd odd>=3, Lam<1: numerical |
| 0.8 | 3 | 1 | 19.02641 | — | 19.02642 | P/gcd odd>=3, Lam<1: numerical |
| 0.9 | 3 | 1 | 49.65234 | — | 49.65234 | P/gcd odd>=3, Lam<1: numerical |
| 1.0 | 3 | 1 | inf (unbounded) | inf | — | Lam>=1, P does not divide k |
| 1.1 | 3 | 1 | inf (unbounded) | inf | — | Lam>=1, P does not divide k |
| 0.5 | 3 | 2 | 2.84093 | — | 2.84093 | P/gcd odd>=3, Lam<1: numerical |
| 0.8 | 3 | 2 | 17.62855 | — | 17.62860 | P/gcd odd>=3, Lam<1: numerical |
| 0.9 | 3 | 2 | 47.49254 | — | 47.49254 | P/gcd odd>=3, Lam<1: numerical |
| 1.0 | 3 | 2 | inf (solver_error) | inf | — | Lam>=1, P does not divide k |
| 1.1 | 3 | 2 | inf (unbounded) | inf | — | Lam>=1, P does not divide k |
| 0.5 | 3 | 3 | 2.37500 | 2.37500 | 2.37500 | P|k (all Lam) |
| 0.8 | 3 | 3 | 6.63200 | 6.63200 | 6.63200 | P|k (all Lam) |
| 0.9 | 3 | 3 | 9.01900 | 9.01900 | 9.01900 | P|k (all Lam) |
| 1.0 | 3 | 3 | 12.00000 | 12.00000 | — | P|k (all Lam) |
| 1.1 | 3 | 3 | 15.64100 | 15.64100 | — | P|k (all Lam) |
| 0.5 | 3 | 5 | 2.60179 | — | 2.60179 | P/gcd odd>=3, Lam<1: numerical |
| 0.8 | 3 | 5 | 15.11120 | — | 15.11120 | P/gcd odd>=3, Lam<1: numerical |
| 0.9 | 3 | 5 | 42.56617 | — | 42.56623 | P/gcd odd>=3, Lam<1: numerical |
| 1.0 | 3 | 5 | inf (solver_error) | inf | — | Lam>=1, P does not divide k |
| 1.1 | 3 | 5 | inf (unbounded_inaccurate) | inf | — | Lam>=1, P does not divide k |
| 0.5 | 4 | 1 | 2.10000 | 2.10000 | 2.10000 | P/gcd even, Lam<1 |
| 0.8 | 4 | 1 | 14.73659 | 14.73659 | 14.73659 | P/gcd even, Lam<1 |
| 0.9 | 4 | 1 | 40.87348 | 40.87348 | 40.87348 | P/gcd even, Lam<1 |
| 1.0 | 4 | 1 | inf (unbounded) | inf | — | Lam>=1, P does not divide k |
| 1.1 | 4 | 1 | inf (unbounded) | inf | — | Lam>=1, P does not divide k |
| 0.5 | 4 | 2 | 1.91667 | 1.91667 | 1.91667 | P/gcd even, Lam<1 |
| 0.8 | 4 | 2 | 13.51556 | 13.51556 | 13.51556 | P/gcd even, Lam<1 |
| 0.9 | 4 | 2 | 38.98472 | 38.98474 | 38.98474 | P/gcd even, Lam<1 |
| 1.0 | 4 | 2 | inf (unbounded_inaccurate) | inf | — | Lam>=1, P does not divide k |
| 1.1 | 4 | 2 | inf (unbounded_inaccurate) | inf | — | Lam>=1, P does not divide k |
| 0.5 | 4 | 3 | 1.82500 | 1.82500 | 1.82500 | P/gcd even, Lam<1 |
| 0.8 | 4 | 3 | 12.53873 | 12.53873 | 12.53873 | P/gcd even, Lam<1 |
| 0.9 | 4 | 3 | 37.28487 | 37.28487 | 37.28487 | P/gcd even, Lam<1 |
| 1.0 | 4 | 3 | inf (unbounded_inaccurate) | inf | — | Lam>=1, P does not divide k |
| 1.1 | 4 | 3 | inf (unbounded_inaccurate) | inf | — | Lam>=1, P does not divide k |
| 0.5 | 4 | 5 | 1.75625 | 1.75625 | 1.75625 | P/gcd even, Lam<1 |
| 0.8 | 4 | 5 | 11.13210 | 11.13211 | 11.13211 | P/gcd even, Lam<1 |
| 0.9 | 4 | 5 | 34.37807 | 34.37809 | 34.37809 | P/gcd even, Lam<1 |
| 1.0 | 4 | 5 | inf (unbounded_inaccurate) | inf | — | Lam>=1, P does not divide k |
| 1.1 | 4 | 5 | inf (unbounded_inaccurate) | inf | — | Lam>=1, P does not divide k |

---

### 6. W4 — unknown $\Lambda\in[\Lambda_{lo},\Lambda_{hi}]$, and common heuristics

#### Proposition B8 (proven)

1. **Absolute minimax.** $E_k(w;\Lambda)$ is non-decreasing in $\Lambda$ for every $w$ (nested classes), hence
   $\sup_{\Lambda\in[\Lambda_{lo},\Lambda_{hi}]}E_k(w;\Lambda)=E_k(w;\Lambda_{hi})$ and the minimax weights are $w^\star(\Lambda_{hi})$ — for any $P$
   and any support. The lower end of the bracket is irrelevant.
2. **Minimax regret, two depths.** With $t(\Lambda)=a/(a+b)=\frac{1+b_k(\Lambda)}{1+2b_k(\Lambda)}$ (decreasing in $\Lambda$),
   $t_1=t(\Lambda_{lo})$, $t_2=t(\Lambda_{hi})$:
   $$\min_{w_P}\max_{\Lambda}\frac{E_k(w;\Lambda)}{E^\star_2(\Lambda)}=\sqrt{1+\frac{\delta^2}{m(1-m)}},\qquad w_P=m:=\frac{t_1+t_2}{2},\quad\delta:=\frac{t_1-t_2}{2},$$
   i.e. *average the two endpoint-optimal weights*.

*Proof.* (2) By Thm B1(5) the squared regret is $1+(w_P-t)^2/(w_P(1-w_P))$, convex in $t$, so its maximum over
$t\in[t_2,t_1]$ is at an endpoint; the endpoint expressions are convex in $w_P$, one decreasing and one increasing on
$[t_2,t_1]$, and cross where $(t_1-w_P)^2=(w_P-t_2)^2$. $\square$

**Table 4 (closed form).** The regret is second-order small: even $[0.5,1.5]$ costs $\le1.3\,\%$.

| k | [Lam_lo, Lam_hi] | w_P*(lo) | w_P*(hi) | minimax-regret w_P | worst regret | design-for-hi @ lo | design-for-lo @ hi | uniform @ lo / hi |
|---|---|---|---|---|---|---|---|---|
| 1 | [0.8, 1.0] | 0.6923 | 0.6667 | 0.6795 | 1.00038 | 1.00148 | 1.00154 | 1.0714 / 1.0541 |
| 1 | [0.9, 1.1] | 0.6786 | 0.6562 | 0.6674 | 1.00028 | 1.00110 | 1.00114 | 1.0619 / 1.0477 |
| 1 | [0.5, 1.5] | 0.7500 | 0.6250 | 0.6875 | 1.00905 | 1.03280 | 1.04083 | 1.1180 / 1.0308 |
| 1 | [0.5, 1.0] | 0.7500 | 0.6667 | 0.7083 | 1.00419 | 1.01550 | 1.01835 | 1.1180 / 1.0541 |
| 2 | [0.8, 1.0] | 0.6289 | 0.6000 | 0.6144 | 1.00044 | 1.00173 | 1.00178 | 1.0327 / 1.0198 |
| 2 | [0.9, 1.1] | 0.6131 | 0.5890 | 0.6010 | 1.00030 | 1.00120 | 1.00123 | 1.0253 / 1.0157 |
| 2 | [0.5, 1.5] | 0.7000 | 0.5588 | 0.6294 | 1.01062 | 1.03964 | 1.04638 | 1.0770 / 1.0069 |
| 2 | [0.5, 1.0] | 0.7000 | 0.6000 | 0.6500 | 1.00548 | 1.02062 | 1.02353 | 1.0770 / 1.0198 |
| 3 | [0.8, 1.0] | 0.6020 | 0.5714 | 0.5867 | 1.00048 | 1.00190 | 1.00194 | 1.0206 / 1.0102 |
| 3 | [0.9, 1.1] | 0.5851 | 0.5604 | 0.5727 | 1.00031 | 1.00124 | 1.00125 | 1.0144 / 1.0073 |
| 3 | [0.5, 1.5] | 0.6818 | 0.5328 | 0.6073 | 1.01157 | 1.04366 | 1.04994 | 1.0641 / 1.0021 |
| 3 | [0.5, 1.0] | 0.6818 | 0.5714 | 0.6266 | 1.00649 | 1.02458 | 1.02770 | 1.0641 / 1.0102 |
| 5 | [0.8, 1.0] | 0.5784 | 0.5455 | 0.5619 | 1.00055 | 1.00218 | 1.00222 | 1.0122 / 1.0041 |
| 5 | [0.9, 1.1] | 0.5597 | 0.5346 | 0.5472 | 1.00032 | 1.00126 | 1.00128 | 1.0071 / 1.0024 |
| 5 | [0.5, 1.5] | 0.6702 | 0.5123 | 0.5913 | 1.01281 | 1.04870 | 1.05489 | 1.0564 / 1.0003 |
| 5 | [0.5, 1.0] | 0.6702 | 0.5455 | 0.6078 | 1.00813 | 1.03091 | 1.03461 | 1.0564 / 1.0041 |

**Table 5 (NUMERICAL): three-depth weights of Thm B5 designed for $\Lambda_{\rm design}$, adversary with $\Lambda_{\rm true}$ ($P=3$).**
Under-estimating $\Lambda$ is the expensive direction, consistent with item 1.

| k | Lam_design | Lam_true | E/eps | E*(Lam_true)/eps | regret |
|---|---|---|---|---|---|
| 1 | 0.8 | 1.0 | 2.35850 | 2.23607 | 1.0548 |
| 1 | 1.0 | 0.8 | 1.91348 | 1.88680 | 1.0141 |
| 1 | 0.9 | 1.1 | 2.51567 | 2.41661 | 1.0410 |
| 1 | 1.1 | 0.9 | 2.08238 | 2.05913 | 1.0113 |
| 1 | 0.5 | 1.5 | 4.12311 | 3.16228 | 1.3038 |
| 1 | 1.5 | 0.5 | 1.53659 | 1.41421 | 1.0865 |
| 3 | 0.8 | 1.0 | 4.38764 | 4.12311 | 1.0642 |
| 3 | 1.0 | 0.8 | 2.83492 | 2.80809 | 1.0096 |
| 3 | 0.9 | 1.1 | 5.08705 | 4.96377 | 1.0248 |
| 3 | 1.1 | 0.9 | 3.42628 | 3.40801 | 1.0054 |
| 3 | 0.5 | 1.5 | 13.16524 | 9.80115 | 1.3432 |
| 3 | 1.5 | 0.5 | 1.80614 | 1.60078 | 1.1283 |

#### Lemma B9 (weight robustness; proven)

For $w,\tilde w\in\Delta_P$: $E_k(\tilde w)^2\le\max_{l:\,w_l>0}\dfrac{w_l}{\tilde w_l}\;E_k(w)^2$.
*Proof.* $\sum_lw_ld_l^2\le\max_l(w_l/\tilde w_l)\sum_l\tilde w_ld_l^2$; rescale. $\square$

Consequences: uniform weights satisfy $E^\star\le E_{\rm unif}\le\sqrt{P\max_lw^\star_l}\,E^\star\le\sqrt P\,E^\star$; any
strictly positive weighting is finite, whereas terminal-only is infinite. Measured factors: Table 1 (uniform
$1.15$–$1.38$, linear $1.07$–$1.38$ for $P\in\{3,4\}$).

---

### 7. W5 — points on a sphere with geodesic distance

**Remark B10.** Let the states and $y^\star$ lie on the unit sphere $\mathbb S\subset H$ with $\rho(x,y)=\arccos\langle x,y\rangle$ and let
$\Phi:\mathbb S\to\mathbb S$ be $\Lambda$-Lipschitz for $\rho$; $d_l=\rho(u_l,y^\star)$.

1. **What survives verbatim.** Every bound proved from Lemma 1.1 and the triangle inequality alone holds in any metric space:
   Thm B1(1) and its consequences B1(3,4) as upper bounds, the stride bounds B4(1), B6(b1) and the fixed-point bound B6(b3)
   (complete metric space, $\Lambda<1$), plus the trivial cap $d\le\pi$.
2. **Tightness of the 1-D results (rigorous, explicit map).** For a unit vector $\nu$ let $g(x)=\arcsin\langle x,\nu\rangle$
   (latitude, 1-Lipschitz) and $\gamma(s)=\cos s\,e+\sin s\,\nu$ ($e\perp\nu$, 1-Lipschitz from $\mathbb R$). Then
   $\Phi:=\gamma\circ(s\mapsto c_0+\Lambda s)\circ g$ is $\Lambda$-Lipschitz on all of $\mathbb S$ for every $\Lambda>0$ and acts on the
   meridian as $s\mapsto c_0+\Lambda s$ as long as $|s|\le\pi/2$. Hence the affine extremal orbits of Thm B1/B4/B6(b1) are
   realised on the sphere whenever they fit into a meridian arc of length $\pi$: e.g. $E_k=\varepsilon\sqrt{a^2/w_P+b^2/w_{P-1}}$
   and the optimal split $a:b$ hold **exactly** on $\mathbb S$ for $\varepsilon$ small enough that
   $s_0,\dots,s_{P+k-1}\in[-\tfrac\pi2,\tfrac\pi2]$ and $d_{P+k}\le\pi$. For $\Lambda<1$ the backward orbit grows like $\Lambda^{-l}$,
   so compactness acts like a built-in bound $D\le\pi$ on $d_0$.
3. **What is lost.** (i) The quadratic certificates of Thm B5 use inner-product identities and hold on $\mathbb S$ only up to
   curvature corrections (item 4). (ii) In Gram variables ($G_{ii}=1$) the constraint reads
   $G_{i+1,j+1}\ge\cos(\min\{\pi,\Lambda\arccos G_{ij}\})$: linear only for $\Lambda=1$ ($G_{i+1,j+1}\ge G_{ij}$); for $\Lambda<1$ the
   function $g\mapsto\cos(\Lambda\arccos g)$ is strictly concave (its second derivative has the sign of
   $-(\Lambda\cos\Lambda\theta\sin\theta-\sin\Lambda\theta\cos\theta)<0$), so the feasible set is non-convex and there is no
   SDP; for $\Lambda>1$ it is convex on $\{\Lambda\theta\le\pi\}$ (a convex, non-linear program). The loss constraint
   $\sum w_l\arccos^2(G_{l\star})\le\varepsilon^2$ is convex and the objective is linear. (iii) Kirszbraun's extension theorem is
   not available in general: the finite-configuration value is an upper bound for the map problem; equality needs a spherical
   extension theorem (Valentine 1945; Lang–Schroeder 1997 for $1$-Lipschitz maps under curvature and diameter hypotheses —
   cited from memory, not re-checked here) or an explicit map as in item 2.
4. **Small-angle limit with constants.** If $u_{l_{\min}},\dots,u_{P+k}$ lie in the cap $B_\rho(y^\star,r)$, $r<\pi/2$
   ($l_{\min}$ = first supervised depth), then chord and arc satisfy $\kappa_r\rho\le|x-y|\le\rho$ with
   $\kappa_r=\frac{\sin r}{r}\ge1-\frac{r^2}{6}$, so the configuration is admissible in the ambient Hilbert space with constant
   $\Lambda/\kappa_r$ and chordal losses $\le$ geodesic losses (unsupervised leading depths are irrelevant in the Euclidean
   problem by the argument of Prop B2(4)). Therefore
   $$E_k^{\rm sph}(w;\Lambda)\ \le\ \kappa_r^{-1}\,E_k^{\rm Euc}(w;\Lambda/\kappa_r).$$
   Conversely, let a Euclidean configuration for the constant $\Lambda\kappa_r$ lie in the ball of radius $r$ about $y^\star$ and
   map it into the cap by the exponential map at $y^\star$: radial distances are preserved and
   $\kappa_r|x-x'|\le\rho(\exp x,\exp x')\le|x-x'|$, so the image is an admissible spherical *configuration* for $\Lambda$ with the
   same $d_l$; hence $E^{\rm sph,conf}_k(w;\Lambda)\ge E_k^{\rm Euc}(w;\Lambda\kappa_r)$. As $\varepsilon\to0$ ($r=O(\varepsilon)$),
   $\kappa_r\to1$ and the Euclidean values are recovered with relative error $O(r^2)$ (the closed forms are smooth in $\Lambda$).

Test: `test_f1b_w5_sphere_latitude_map_realises_two_depth_bound`.

---

### 8. Finite precision ($u=2^{-7}$, format (1,8,7))

* **Evaluate the weights without cancellation.** Use $\sigma_q$, $\sigma_q-1=\sum_{i=1}^{q-1}\Lambda^{2i}$ (summed directly) and
  $\omega=(\Lambda^2\sigma_q(\sigma_q+(\sigma_q-1)),\ \Lambda^{2q},\ \sigma_q+2\Lambda^2\sigma_q^2)$; the textbook forms $2T-\Lambda$,
  $1-\Lambda^{k+1}$, $(1-\Lambda^{k})/(1-\Lambda)$ cancel catastrophically near $\Lambda=1$. All terms are positive, so with
  rounding after every operation the computed $\hat\omega_l$ satisfy $|\hat\omega_l-\omega_l|\le\gamma\,\omega_l$,
  $\gamma\le(2k+8)u$ (tested for $k\le8$, $\Lambda\in[0.3,2.5]$; measured $\le0.1$).
* **Effect on the guarantee (Lemma B9):** $E_k(\hat w)\le\sqrt{(1+\gamma)/(1-\gamma)}\;E^\star$ — first order in $\gamma$, no
  amplification by conditioning.
* **Two depths, exact:** rounding $(t,1-t)$ to (1,8,7) and renormalising gives
  $E/E^\star=\sqrt{1+t(1-t)(\delta_1-\delta_2)^2/((1+\delta_1)(1+\delta_2))}\le\sqrt{1+u^2/(1-u)^2}\le1+3.1\cdot10^{-5}$:
  the worst-case bound is second-order insensitive to weight rounding.

Test: `test_f1b_weight_rounding_1_8_7_is_harmless`.

---

### 9. Complexity

* **Closed-form weights:** $O(k)$ — $k$ multiplications and $k$ additions for the geometric sums plus $\le8$ operations;
  3 output scalars (24 B in binary64), no workspace. Independent of the state dimension $N$.
* **Supervision cost** is what depends on $N$: $3N$ flops per supervised depth, so sparse optimal supports are cheaper than
  uniform all-depth supervision and need fewer stored states:

| N | loss flops / supervised depth (3N) | uniform, P=4 | three-depth window | first+last only | closed-form weights (k=5) |
|---|---|---|---|---|---|
| 1024 | 3072 | 12288 | 9216 | 6144 | 18 flops, 3 scalars (24 B) |
| 2048 | 6144 | 24576 | 18432 | 12288 | 18 flops, 3 scalars (24 B) |
| 4096 | 12288 | 49152 | 36864 | 24576 | 18 flops, 3 scalars (24 B) |
| 8192 | 24576 | 98304 | 73728 | 49152 | 18 flops, 3 scalars (24 B) |
| 16384 | 49152 | 196608 | 147456 | 98304 | 18 flops, 3 scalars (24 B) |
| 32768 | 98304 | 393216 | 294912 | 196608 | 18 flops, 3 scalars (24 B) |

  The weight evaluation ($\le2k+8$ flops) is below $1\,\%$ of a single loss evaluation already at $N=1024$, so there is no
  regime in which the optimal weights cost more than the uniform heuristic.
* **SDP (needed only for $P\ge4$ non-commensurate, robust-$k$ design, or a bound $D$):** Gram dimension $n=P+k$,
  $\binom{n-1}{2}$ Lipschitz constraints $+\,P$ depth constraints (with $u_0$: $n+1$ and $\binom n2$; the lead's unreduced
  count $P+k+3$ is not needed). Interior-point cost per iteration $O(m^2n^2+mn^3+m^3)$ with $m=\binom{n-1}{2}+P$. Measured:

| P | k | Gram dim n=P+k | Lipschitz constraints C(n-1,2) | depth constraints | wall time (cvxpy+CLARABEL, 1 shared core) |
|---|---|---|---|---|---|
| 2 | 1 | 3 | 1 | 2 | 0.005 s |
| 3 | 2 | 5 | 6 | 3 | 0.011 s |
| 4 | 5 | 9 | 28 | 4 | 0.037 s |
| 4 | 12 | 16 | 105 | 4 | 0.190 s |
| 8 | 16 | 24 | 253 | 8 | 0.507 s |

---

### 10. Conjectures and follow-ups

* **C1 (gcd reduction).** $V^\star(\Lambda,P,k)=V^\star(\Lambda^g,1+\tfrac{P-1}{g},\tfrac kg)$ for $g=\gcd(P-1,k)$, with optimal weights
  supported on depths $\equiv1\pmod g$. "$\le$" is Thm B4(2); "$=$" is proven for $(P-1)\mid k$. Evidence: Table 2
  ($(P,k)\in\{(5,2),(5,6),(7,2),(7,3)\}$, three $\Lambda$ each, rel. diff $\le3\cdot10^{-7}$). Missing step: extract a $g$-th root of the
  extremal configuration whose intermediate points stay in the unit ball.
* **C2 (similarity principle for terminal-only supervision).** For $\Lambda<1$, $E_k=E_{\rm sim}$ of (2.4): the worst
  $\Lambda$-Lipschitz map is a planar similarity. Lower bound proven; equality proven for $P\mid k$ and $P/\gcd(P,k)$ even;
  240 SDP instances agree to $\le1.4\cdot10^{-5}$. A proof would be a nonlinear von-Neumann-type inequality.
* **C3 (nonexpansive limit).** For $\Lambda=1$, $k=1$: $E^\star_P/\varepsilon$ decreases to a limit in $[1.41,1.42]$ —
  conjecturally $\sqrt2$ — with $E^\star_P/\varepsilon=\sqrt2+2/P+O(P^{-2})$; in contrast $E^\star_P\to\varepsilon$ geometrically for
  $\Lambda<1$ (Thm B4(5)) and $E^\star_P$ stays near $1.86\,\varepsilon$ for $\Lambda=1.1$. Evidence (NUMERICAL, weak: extrapolation
  from $P\le32$; fits in $1/P$ give $1.4154$–$1.4173$):

| P | E*_P/eps (Lam=1, k=1) | sqrt(2) + 2/P | Lam=0.9 | Lam=1.1 |
|---|---|---|---|---|
| 2 | 3.000000 | 2.414214 | 2.800000 | 3.200000 |
| 3 | 2.236068 | 2.080880 | 2.059126 | 2.416609 |
| 4 | 1.971977 | 1.914214 | 1.792798 | 2.158140 |
| 5 | 1.839233 | 1.814214 | 1.651329 | 2.037175 |
| 6 | 1.759317 | 1.747547 | 1.560239 | 1.970631 |
| 7 | 1.705815 | 1.699928 | 1.494316 | 1.930500 |
| 8 | 1.667386 | 1.664214 | 1.442950 | 1.904994 |
| 10 | 1.615559 | 1.614214 | 1.365147 | 1.876996 |
| 12 | 1.582078 | 1.580880 | 1.306324 | 1.864016 |
| 14 | 1.558091 | 1.557071 | 1.257965 | 1.857669 |
| 16 | 1.540123 | 1.539214 | — | — |
| 20 | 1.515171 | 1.514214 | — | — |
| 24 | 1.498680 | 1.497547 | — | — |
| 28 | 1.486929 | 1.485642 | — | — |
| 32 | 1.478101 | 1.476714 | — | — |

* **C4 (structure for $\gcd(P-1,k)=1$).** The optimal Gram matrix has rank $P-1$, all supervised depths are active
  ($d_l=\varepsilon$, all $w^\star_l>0$), and for $P\ge4$ the extremal map is not a similarity. Observed for
  $P\in\{4,5,6\}$; no closed form found ($V^\star(1,4,1)=3.8886951$, $V^\star(1,4,2)=6.4655172$).
* **Open problem.** Closed form for the robust multi-$k$ weights of §4.6, and the analogue of Thm B5 for a window of four depths.

**Kills recorded here (for `kills/` once the lead registers them):**
(K1) "multi-depth supervision does not beat two-depth for $\Lambda\ge1$" — false, Cor B3;
(K2) "a bound on $|u_0-y^\star|$ makes terminal-only extrapolation finite" — false for $\Lambda\ge1$, $P\nmid k$, Thm B6(b2);
(K3) "terminal-only worst case with bound $D$ is $\max_\zeta|\varepsilon+(D+\varepsilon)R(\zeta)|$" — false, the phase of $u_0$ must be free;
(K4) "optimal weights are geometric in depth" — false (non-monotone, with exact zeros in commensurate cases).

---

### 11. Files and reproduction (all under `scratch/coord-3/f1-pep/`)

| File | Content |
|---|---|
| `PART_B.md` / `PART_B.template.md` | this document / its source |
| `test_f1_pep.py` | 21 tests, self-contained, $\approx1.5$ s; 14 solver-free (closed forms, certificates in exact rational arithmetic, extremal orbits, (1,8,7) rounding, sphere), 7 SDP tests that `pytest.skip` without cvxpy/solver (verified with a simulated missing cvxpy: 14 passed, 7 skipped) |
| `f1b_sdp.py` | adversary SDP (sup-norm or weighted, optional $D$, optional $v$) and joint weight-design dual |
| `f1b_closed_forms.py` | all closed forms, brackets, formula (2.4), regret formulas |
| `f1b_verify_certificate_symbolic.py` | sympy proof of the two certificate identities of Thm B5 ($\sigma$ symbolic) |
| `f1b_robust_k.py` | robust multi-$k$ design SDP |
| `f1b_tables.py` → `f1b_tables.json` | all numerical tables ($\approx10$ s); merges `f1b_asymptotic_P.json`, `f1b_k_robustness.json`, `f1b_robust_k.json` |
| `f1b_md_tables.py` | renders the tables of this file |
| `explore/explore1..20.py` | exploratory scripts in chronological order (run from this directory) |

References (from memory, not re-fetched): M. D. Kirszbraun (1934); F. A. Valentine (1945); U. Lang & V. Schroeder,
*Kirszbraun's theorem and metric spaces of bounded curvature* (GAFA 1997); Y. Drori & M. Teboulle (2014) and
A. Taylor, J. Hendrickx, F. Glineur (2017) for performance estimation; E. Ryu, A. Taylor, C. Bergeling, P. Giselsson (2020)
for operator interpolation via Kirszbraun.


# Part C — Floating-point analysis

*Merged from `scratch/coord-3/fp/FP_F1.md`.*

## FP-F1 — Floating-point bounds for the iterated RMS-normalised map (claims P7–P9)

Machine checks: `test_fp_f1.py` (10 tests, 1.8 s). Exploration: `explore_f1.py` → `explore_f1.json`.
Arithmetic model and notation as in `FP_E1.md` §0: `b64` (u = 2^-53, c_f = 2), `b32` (u = 2^-24, c_f = 4), `f7` = pure (1,8,7),
correctly rounded ops, **u = u_7 = 2^-8** (not 2^-7), c_f = 1; `e7` = engine model (F_7 operands, binary32 accumulation,
result stored in F_7). γ_a = au/(1−au) for real a ≥ 1; if 1+θ = Π_{i≤n}(1+δ_i)^{±1} then √(1+θ) ∈ [(1−u)^{n/2}, (1−u)^{−n/2}],
i.e. a square root halves the subscript. Lemma L (log1p(r(1+θ_a)) = log1p(r)(1+ζ), |ζ| ≤ γ_a, r ≥ 0) is proved in `FP_E2.md`.

### 1. P7 — the projection Π(x) = √d · x/‖x‖₂

Algorithm: s = fl(Σ_i fl(x_i²)), ρ = fl(√(fl(s/d))), y_i = fl(x_i/ρ).

**Theorem 7.1.** Let n_s be the number of roundings a term x_i² can accumulate in s (recursive, *or any other order*: n_s = d;
pairwise: n_s = 1+⌈log₂d⌉). Barring over/underflow, for every i
  |ŷ_i − Π(x)_i| ≤ γ_a |Π(x)_i|,  a = (n_s+1)/2 + 2  (+1/2 if d is not representable in the format),
hence ‖ŷ − Π(x)‖₂ ≤ γ_a √d and |‖ŷ‖₂/√d − 1| ≤ γ_a. Explicitly a = d/2 + 5/2 (recursive), a = ⌈log₂d⌉/2 + 3 (pairwise).
*Engine model.* For x ∈ F_7^d the squares are exact in binary32 (16-bit products), so with binary32 accumulation and a final
store to F_7: |ŷ_i − Π(x)_i| ≤ (u_7 + γ^{(32)}_{a32}(1+u_7))|Π(x)_i|, a32 = d/2 + 2 (recursive), ⌈log₂d⌉/2 + 5/2 (pairwise);
i.e. **η = c·u_7·√d with c ≤ 1 + γ^{(32)}_{a32}(1+u_7)/u_7**: c ≤ 1.0000008 (pairwise, d ≤ 32768), c ≤ 1.252 (recursive, d = 32768).
*Proof.* ŝ = s(1+θ_{n_s}) (nonnegative terms); fl(ŝ/d) adds one rounding; the square root halves the subscript and adds one;
the division adds one: ŷ_i = y_i(1+θ)(…) with total exponent (n_s+1)/2 + 2. ∎

Overflow/underflow in the 8-bit exponent range (binary32 and (1,8,7) alike): ‖x‖² overflows iff ≥ (2−2^-8)·2^127 ≈ 3.4e38,
i.e. RMS(x) ≳ 1.8e19/√d (max|x_i| ≤ 9.8e16 is safe for d = 32768); squares lose accuracy when RMS(x) < 2^-63 ≈ 1.1e-19 and vanish
below ≈ 2^-67. Failing inputs (asserted): x = 1e20·𝟙 ⇒ Π(x) = 0 (x/inf); x = 1e-25·𝟙 ⇒ inf. Because Π(2^t x) = Π(x), an exact
power-of-two prescaling by the exponent of max|x_i| removes both. States on the RMS sphere (|x_i| ~ 1, ‖x‖² = d ≤ 2^15) are
far inside the range.

**Pure (1,8,7) accumulation of ‖x‖² is refuted for d ≥ 257**: the running sum saturates at 2^8. Failing input: d = 1024,
x = 𝟙 ⇒ ŝ = 256, Π̂(x) = 2·𝟙; d = 32768 ⇒ error 2640 u (factor 11). Pairwise or binary32 accumulation is mandatory.

| d | model | summation | max comp. rel. err / u | ‖err‖₂ / (u√d) | bound / u | err/bound |
|---|---|---|---|---|---|---|
| 64 | b64 / b32 / f7 | recursive | 3.6 / 3.2 / 3.2 | 2.1 / 2.4 / 2.5 | 34.5 / 34.5 / 39.9 | 0.10 / 0.09 / 0.08 |
| 64 | b64 / b32 / f7 | pairwise | 2.0 / 2.3 / 2.3 | 1.2 / 1.5 / 1.6 | 6 / 6 / 6.14 | 0.33 / 0.38 / 0.37 |
| 64 | e7 | either | 0.97 | 0.52 | 1.00 | 0.97 |
| 1024 | b64 / b32 | recursive | 11.4 / 8.4 | 10.2 / 7.6 | 515 | 0.022 / 0.016 |
| 1024 | f7 | recursive | **256** | 256 | vacuous | — |
| 1024 | b64 / b32 / f7 | pairwise | 2.8 / 2.1 / 2.1 | 1.5 / 1.3 / 1.6 | 8 / 8 / 8.26 | 0.35 / 0.27 / 0.25 |
| 1024 | e7 | either | 0.98 | 0.66 | 1.01 / 1.00 | 0.97 |
| 32768 | b64 / b32 | recursive | 24.3 / 84.6 | 22.5 / 83.7 | 16387 | 0.0015 / 0.0052 |
| 32768 | f7 | recursive | **2640** | 2640 | vacuous | — |
| 32768 | b64 / b32 / f7 | pairwise | 2.4 / 2.5 / 1.6 | 1.3 / 1.5 / 0.94 | 10.5 / 10.5 / 10.9 | 0.23 / 0.23 / 0.15 |
| 32768 | e7 | recursive / pairwise | 0.97 | 0.62 | 1.25 / 1.00 | 0.77 / 0.97 |

(Gaussian, scaled Gaussian, spiky and constant inputs; d = 777 — not representable in F_7 — is in the JSON and in the test.)

### 2. P8 — inexact fixed-point iteration with rounded state

**Theorem 8.1 (stagnation floor).** Let u* = T(u*), B = B̄(u*, r) (ℓ₂) and ‖T(x) − u*‖ ≤ γ‖x − u*‖ on B, γ < 1. Let the computed
iteration satisfy x̂_{l+1} = T(x̂_l) + ε_l, ‖ε_l‖ ≤ η, with e_0 = ‖x̂_0 − u*‖ ≤ r and η ≤ (1−γ) r. Then all iterates stay in B and
  e_l ≤ γ^l e_0 + η (1−γ^l)/(1−γ) ≤ γ^l e_0 + η/(1−γ).
Every fixed point and every periodic orbit of the *computed* map x ↦ T(x)+ε(x) inside B lies within η/(1−γ) of u*.
*Proof.* e_{l+1} ≤ γ e_l + η ≤ γ r + (1−γ) r; induction. For a periodic orbit take the maximum of e over the orbit. ∎

**Per-step perturbation η = c·u·√d.** (i) State stored by RN in F_7 after an (essentially) exact step: c ≤ 1 (componentwise
relative error < u, also under double rounding), measured c ≈ 0.43 on generic states. (ii) Stochastic rounding: c < 2 in the
worst case, rms c ≈ 0.60. (iii) Engine evaluation of Π (§1): c ≤ 1.0000008 / 1.252. (iv) Whole step x ↦ fl(Π(fl(x + fl(F(x)))))
in one format, F evaluated with ‖fl(F) − F‖ ≤ η_F: by Dunkl–Williams ‖Π(a) − Π(b)‖ ≤ 2√d‖a−b‖/(‖a‖+‖b‖),
 η ≤ √d·(γ_a + 2ε_w/(2−ε_w)), ε_w = (u‖w‖ + (1+u)(η_F + u‖F(x)‖))/‖w‖, w = x + F(x);
for the test map below (F = βv, η_F ≤ uβ√d) this is η ≤ γ_{a+3}√d: c = d/2 + 5.5 (any summation order), ⌈log₂d⌉/2 + 6 (pairwise).

**Concrete contractive example.** T(x) = Π(x + βv), ‖v‖ = √d, u* = v, DT(v) = γ·P_{v⊥} with **γ = 1/(1+β)**.
**Lemma 8.2.** If ‖x‖ ≥ ν₀√d (ν₀ ≤ 1) and ∠(x, v) ≤ θ₀ < π/2 then ‖T(x) − v‖ ≤ γ_eff‖x − v‖, γ_eff = γ/(ν₀ cos(θ₀/2)).
*Proof.* ‖DT(y)‖₂ = √d/‖y + βv‖. On the segment y_s = v + s(x−v): ‖y_s + βv‖²/d ≥ ν₀²[a² − 2s(a−s)(1−cos θ)] ≥ ν₀²a²cos²(θ/2),
a = 1+β; apply the mean-value inequality. ∎ (ν₀ = 1−u for RN-stored states, 1−2u for SR.)

**Theorem 8.3 (stochastic rounding).** If x̂_{l+1} = sr(y_l) with E[x̂_{l+1} | x̂_l] = y_l (exact for binary32 y_l, Lemma 0.3 of
FP_E1), ‖y_l − T(x̂_l)‖ ≤ η₃₂ and E[‖x̂_{l+1} − y_l‖² | x̂_l] ≤ σ² (σ² ≤ u²‖y_l‖² ≈ u²d), and the iterates stay in B (guaranteed when
2u√d(1+o(1)) ≤ (1−γ)r), then with a_l := (E e_l²)^{1/2}: a_{l+1}² ≤ (γ a_l + η₃₂)² + σ², hence
  limsup a_l ≤ η₃₂/(1−γ) + σ/√(1−γ²).
*Proof.* The rounding error is conditionally centred, so the cross term vanishes; a ↦ √((γa+η)²+σ²) is monotone and maps
a* = η/(1−γ) + σ/√(1−γ²) below itself. ∎ The RN floor u√d/(1−γ) is replaced by u√d/√(1−γ²): a gain √((1+γ)/(1−γ)).

**Experiments** (d = 64, start angle 0.3 rad; distances in units of √d; "nominal floor" = η/(1−γ) with η = u√d for b32/f7-RN,
2u√d for f7-SR, the worst-case γ_{d/2+5.5}√d = 37.5u√d for b64; the one-step inequality e_{l+1} ≤ γ_eff e_l + η held at **every**
step of **every** run, the cumulative bound in every run with γ_eff < 1):

| γ | 1/(1−γ) | f7 RN: final distance (stall step) | nominal / rigorous floor | ratio | f7 SR: tail max | b32: final (stall step) | b32 ratio to nominal | b64 final (stall step) |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 2 | 3.19e-3 (16) | 7.81e-3 / 7.93e-3 | 0.41 | 3.24e-3 | 5.5e-8 (32) | 0.46 | 9.7e-17 (62) |
| 0.9 | 10 | 1.73e-2 (82) | 3.91e-2 / 4.53e-2 | 0.44 | 3.71e-3 | 3.5e-7 (187) | 0.59 | 2.3e-15 (377) |
| 0.99 | 100 | 0.156 (655) | 0.391 / hypotheses fail (γ_eff = 1.005) | 0.40 | 9.2e-3 | 3.5e-6 (1714) | 0.58 | 3.1e-14 (3714) |
| 0.999 | 10³ | 0.295 (647): frozen near start 0.299 | 3.91 > diameter: vacuous | — | 2.1e-2 | 3.4e-5 (14900) | 0.58 | 2.1e-13 (34991) |
| 1−10⁻⁴ | 10⁴ | 0.299 (360): frozen | vacuous | — | 5.2e-2 (6·10⁴ steps) | not converged in 6·10⁴ steps | — | not converged |
| 1−10⁻⁶ | 10⁶ | stalls at step 1 | vacuous | — | not converged | not converged | — | not converged |
| 1−10⁻⁸ | 10⁸ | stalls at step 1 | vacuous | — | not converged | stalls at step 1 from a near start | vacuous (1/(1−γ) > 1/u₃₂) | bound verified over 6·10⁴ steps; floor 4.2e-7 |

Findings. (1) **Deterministic RN cannot stall strictly above the floor** (Theorem 8.1), and never did; it **does stall at a
constant fraction ≈ 0.4–0.6 of η/(1−γ)**, so the 1/(1−γ) law is sharp up to a factor ≈ 2. All RN runs ended in a fixed point
of the rounded map (period 1); one binary64 run (γ = 0.9, start 10⁻³) ended in a period-2 cycle inside the floor.
(2) The theorem is **non-vacuous only for 1/(1−γ) ≲ 1/u**: in (1,8,7) the rigorous hypotheses already fail at γ = 0.99
(empirically the stall is still 0.40·u/(1−γ)), and for γ ≥ 0.999 the iteration freezes wherever it is started; binary32
reaches its limit at 1/(1−γ) = 10⁸ ≈ 1/u₃₂; only binary64 supports an effective condition number 10⁸ (floor 10⁸·η ≈ 4·10⁻⁷√d).
(3) **Stochastic rounding changes the floor**: no stalls or cycles; rms distance (4 seeds, start 0.05) vs RN:

| γ | d | RN tail rms | SR tail rms | SR prediction σ/√(1−γ²) (measured σ) | SR/prediction | measured σ/(u√d) |
|---|---|---|---|---|---|---|
| 0.5 | 64 / 1024 | 3.1e-3 / 3.2e-3 | 2.4e-3 / 2.3e-3 | 2.5e-3 / 2.3e-3 | 0.96 / 1.00 | 0.55 / 0.52 |
| 0.9 | 64 / 1024 | 1.83e-2 / 1.96e-2 | 2.8e-3 / 2.4e-3 | 3.0e-3 / 2.6e-3 | 0.92 / 0.92 | 0.34 / 0.29 |
| 0.99 | 64 / 1024 | 4.5e-2 / 4.6e-2 (stalled at start) | 5.4e-3 / 2.8e-3 | 5.5e-3 / 3.4e-3 | 0.97 / 0.81 | 0.20 / 0.12 |
| 0.999 | 64 / 1024 | 5.0e-2 / 5.0e-2 (frozen) | 1.2e-2 / 5.4e-3 | 1.3e-2 / 6.5e-3 | 0.94 / 0.84 | 0.15 / 0.07 |

At γ = 0.9999 RN stays at 0.299 while SR reaches 0.052. The measured SR variance σ² *decreases* as γ → 1 (near a stall the
target T(x)_i is close to the grid point x_i, so f(1−f) is small) — the SR floor grows much more slowly than (1−γ)^{-1/2};
this "self-quenching" is observed, not proved (follow-up conjecture).

### 3. P9 — halting quantities

**Survival S_l = Π_{j≤l}(1−λ_j), λ_j = σ(a_j).** The direct product is **refuted**: fl(σ(a)) = 1 for a ≥ 6.3 / 17.4 / 37.5
(f7 / b32 / b64), so 1 − fl(σ(a)) = 0 (failing inputs a = 7 / 18 / 40: S = 0 instead of 9.1e-4 / 1.5e-8 / 4.2e-18); its relative
error per factor is ≈ u(1+e^{a_j}).
* (a) Product of μ_j = fl(1/fl(1+fl(e^{a_j}))) = σ(−a_j): **|Ŝ_l − S_l| ≤ γ_{l(c_f+3)−1} S_l** (barring underflow of S).
* (b) Log domain, using log(1−σ(a)) = −softplus(a), softplus(a) = max(a,0) + log1p(e^{−|a|}):
  **|fl(log S_l) − log S_l| ≤ γ_{2c_f+l} |log S_l|** (Lemma L; all terms nonnegative); exponentiating gives relative error
  ≤ exp(γ_{2c_f+l}|log S_l|)(1+γ_{c_f}) − 1 on S_l — worse than (a) once |log S| ≳ 3, better conditioned for log S itself.

| fmt | P | direct product: max rel. err | (a) rel/u, bound/u, err/bound | (b) rel/u, bound/u, err/bound |
|---|---|---|---|---|
| b64 | 3 / 8 / 48 | 1 / 1 / 1.9 | 3.8, 14, 0.27 / 6.3, 39, 0.16 / 19.4, 239, 0.08 | 2.0, 7, 0.28 / 3.2, 12, 0.27 / 4.6, 52, 0.09 |
| b32 | 3 / 8 / 48 | 1 / 1 / — | 5.3, 20, 0.27 / 8.6, 55, 0.16 / 17.9, 335, 0.05 | 2.4, 11, 0.22 / 2.6, 16, 0.16 / 5.8, 56, 0.10 |
| f7 | 3 / 8 / 48 | 1 / 1 / 3.0 | 4.2, 11.5, 0.36 / 6.6, 35.3, 0.19 / 16.3, 752, 0.02 | 2.0, 5.1, 0.39 / 2.7, 10.4, 0.26 / 6.7, 62.1, 0.11 |

(a_j uniform in [−40,40], [−5,5], [20,40], N(0,0.1²); "1" = 100 %.)

**KL(q ‖ truncated geometric prior).** q_l = S_{l−1}λ_l (l < P), q_P = S_{P−1}; prior hazard ρ. Chain rule in hazard form:
KL = Σ_{l<P} S_{l−1}·kl(λ_l‖ρ), kl(λ‖ρ) = λ(L_ρ − sp(−a)) + (1−λ)(L'_ρ − sp(a)), L_ρ = −log ρ, L'_ρ = −log(1−ρ), with λ = σ(a),
1−λ = σ(−a) computed separately and S by (a).
**Theorem 9.1.** |K̂L − KL| ≤ γ_c · (H(q) + CE(q, prior)), **c = (P+1)c_f + 4P − 1**, where H(q) + CE = 2H(q) + KL.
*Proof.* Each of the four signed products λL_ρ, λ·sp(−a), (1−λ)L'_ρ, (1−λ)·sp(a) carries ≤ 3c_f+6 roundings after the inner
subtraction, product and addition; S_{l−1} adds (l−1)(c_f+3), the outer product 1, the outer sum ≤ P−2; and
Σ_l S_{l−1}[λ_l(L_ρ + sp(−a_l)) + (1−λ_l)(L'_ρ + sp(a_l))] = CE + H. ∎
The absolute error is always O(P u); the *relative* error is γ_c(1 + 2H/KL), unbounded as q → prior (inherent to any
evaluation from logs). The naive Σ q log(q/p) with q from the direct product returns NaN whenever some 1−fl(σ(a)) = 0.

| fmt | P | c | max abs err / u | err/bound | max rel err / u when q ≈ prior | naive non-finite (a ∈ [−40,40]) |
|---|---|---|---|---|---|---|
| b64 | 3 / 8 | 19 / 49 | 3.2 / 10.1 | 0.12 / 0.08 | 6.4e4 / 1.0e4 | 10 % / 24 % |
| b32 | 3 / 8 | 27 / 67 | 6.9 / 10.4 | 0.10 / 0.05 | 1.3e6 / 1.2e4 | 48 % / 89 % |
| f7 | 3 / 8 | 15 / 40 | 8.2 / 10.1 | 0.20 / 0.06 | 6.1e5 / 1.1e4 | 71 % / 99 % |

**Soft Snell recursion.** W_P = ℓ_P, W_l = −β log(λ₀e^{−ℓ_l/β} + (1−λ₀)e^{−W_{l+1}/β}) = softmin_β(x_l, y_l), x_l = ℓ_l + βL₀,
y_l = W_{l+1} + βL₁, L₀ = softplus(−a₀) = −log λ₀, L₁ = softplus(a₀), evaluated as
min(x,y) − β·log1p(exp(−|x−y|/β)) (logaddexp form), losses 0 ≤ ℓ_l ≤ Λ, β > 0.
**Theorem 9.2.** Let κ₁ = (γ_{c_f} + γ_2/(e(1−γ_2)))(1+γ_{c_f+1}) + γ_{c_f+1} log 2 (κ₁/u = 3.16 / 8.20 / 4.82 for f7 / b32 / b64).
(i) Per step, with E_l = |Ŵ_l − W_l|: **E_l ≤ E_{l+1} + τ_l** (errors are *not amplified*: softmin is 1-Lipschitz in the sup norm),
 τ_l = max(u x_l + (1+u)γ_{2c_f+2}βL₀, u|Ŵ_{l+1}+βL₁| + (1+u)γ_{2c_f+2}βL₁) + u|softmin_β(x̂_l, ŷ_l)| + (1+u)βκ₁.
(ii) A priori: **E_1 ≤ (P−1)(1+u)^{2(P−2)} [ (2+u)uΛ + (1+u)β(γ_{2c_f+3} max(L₀,L₁) + κ₁) ]**.
(iii) β → 0: E_1 → ≤ 2(P−1)uΛ(1+O(Pu)) — no blow-up; the recursion tends to the hard Snell envelope min(·,·). β = 0 itself is
excluded (0/0 when x = y).
*Proof.* ẑ = z(1+θ_2), z = |x̂−ŷ|/β; |fl(e^{−ẑ}) − e^{−z}| ≤ e^{−z}[(e^{zγ_2}−1) + e^{zγ_2}γ_{c_f}] ≤ γ_2/(e(1−γ_2)) + γ_{c_f}; log1p is
1-Lipschitz on [0,∞) and ≤ log 2 there; the product by β and the final subtraction add (1+θ_{c_f+1}) and u|W'|. The input
errors are |x̂−x| ≤ u x + (1+u)γ_{2c_f+2}βL₀ and the analogue for y; |softmin(x̂,ŷ) − softmin(x,y)| ≤ max(|x̂−x|, |ŷ−y|).
(ii) follows from W_l ∈ [0,Λ] and E_l ≤ (1+u)²E_{l+1} + A. ∎

| fmt | β = 10 | 1 | 0.1 | 10⁻² | 10⁻⁴ | 10⁻⁸ | naive form |
|---|---|---|---|---|---|---|---|
| b64: err/(u\|W\|), err/bound | 6.4, 0.07 | 8.2, 0.13 | 2.7, 0.21 | 3.6, 0.25 | 5.6, 0.26 | 4.4, 0.25 | non-finite: 98 % at β = 10⁻⁴, 100 % at 10⁻⁸ |
| b32 | 8.1, 0.05 | 4.1, 0.10 | 2.7, 0.22 | 3.2, 0.29 | 5.3, 0.25 | 4.1, 0.26 | error 6.2 at β = 0.1; non-finite 78 % at 10⁻², 100 % below |
| f7 | 5.7, 0.11 | 3.0, 0.22 | 2.6, 0.26 | 3.9, 0.16 | 2.4, 0.09 | 0.003, 2e-5 | error 7.1 at β = 0.1; non-finite 80 % at 10⁻², 100 % below |

(P ∈ {3, 8}, ℓ ~ U[0,10], a₀ ∈ [−40,40]; rigorous bound = Σ_l τ_l.) Failing inputs of the naive form (asserted, all three
formats): ℓ = (5,3,4), β = 10⁻³ ⇒ log(0) = −inf; ℓ = (10, 0), β = 1/8, a₀ = 40 ⇒ 1−fl(σ(40)) = 0 and W₁ = 10 instead of 5.

### 4. Status of the claims

| claim | verdict |
|---|---|
| P7 | proven + tested: componentwise γ_{d/2+5/2} (any order) / γ_{⌈log₂d⌉/2+3} (pairwise); engine c ≤ 1.252 at d = 32768; pure-(1,8,7) accumulation **refuted** for d ≥ 257; exponent-range failures at ‖x‖ ~ 1e±20 fixed by exact prescaling |
| P8 floor γ^l e₀ + η/(1−γ) with η = c u √d | proven + tested (c ≤ 1 for RN state storage, measured 0.43); RN stalls *inside* the floor at 0.4–0.6 of it, can cycle (period 2 seen), never above; vacuous once 1/(1−γ) ≳ 1/u (f7: γ ≥ 0.99 hypotheses fail, γ ≥ 0.999 frozen); 1e8 testable only in binary64 |
| P8 stochastic rounding | proven mean-square floor σ/√(1−γ²) (+η₃₂/(1−γ)); tested for γ ∈ {0.5, 0.9}; observed 5–17× below RN for γ ≥ 0.9 and progress where RN is frozen |
| P9 survival | direct product **refuted** (a ≥ 7 / 18 / 40); σ(−a) product γ_{l(c_f+3)−1} and softplus sum γ_{2c_f+l} proven + tested |
| P9 KL | hazard form: \|err\| ≤ γ_{(P+1)c_f+4P−1}(H + CE) proven + tested; naive form NaN |
| P9 Snell | per-step non-expansive bound, a-priori P-step bound, β → 0 limit proven + tested for β ∈ [10⁻⁸, 16], a₀ ∈ [−40, 40] |

Complexity: Π costs 2d+2 flops + 1 sqrt (pairwise: same count, log₂d depth); state store d roundings (16 random bits per
component for SR); halting quantities O(P) with 2 exp + 2 log1p per step; Snell 1 exp + 1 log1p per step. No N-dependent crossover.
