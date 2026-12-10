# H2 theory: randomized Hadamard + block-scaled E2M1 quantisation

Author: h2-theorist (coord-4). Scratch scripts: `scratch/coord-4/h2-theorist/` (each claim below cites
the script that checks it). Status labels: **[PROVED]** = full proof here; **[NUM]** = numerical only.

## 0. Setting and conventions

* `G = {0, ±.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`, positive points g_0..g_7 = 0,.5,1,1.5,2,3,4,6, midpoints
  mu_j = .25,.75,1.25,1.75,2.5,3.5,5, half-widths h_j = .25 (j<=3), .5 (j=4,5), 1 (j=6).
* `Q_s(v)_i = s * RN_G(v_i/s)` (nearest point, saturating at ±6). Normalised error e(t) = (t - RN_G(t))^2 for t >= 0.
* amax scale: exact `s = A/6`, A = max_i |v_i|; or rounded `s = RN_8(A/6)` ((1,8,7) has 8 significant
  bits, so **u = 2^-8** is the unit roundoff; 2^-7 is the machine epsilon).
* Pipeline: T = H D / sqrt(n) (Sylvester H, symmetric, H^2 = nI), y = T x, x_hat = T^T Q(y). T is orthogonal,
  so ||x - x_hat|| = ||y - Q(y)|| and ||x|| = ||y||.
* **Shared quantiser `verify/float_formats.py::quantize_fp4_e2m1_block` deviates from the exact model** in three
  ways. (i) ties go to the LOWER grid index (argmin), so +0.25s goes to 0 but -0.25s goes to -0.5s. The
  quantiser is not odd at ties, but error magnitudes are unchanged. (ii) the scale is double-rounded:
  fp32(A/6), then RN_8. (iii) v/s is computed in fp32 (relative perturbation <= 2^-24). Effects (ii) and (iii)
  are O(2^-24) on every bound below. Because RN_8 can round A/6 down, A/s can reach 6(1+u) and then
  **saturates** to 6.

## 1. Exact worst case per block [PROVED]

**Theorem 1.** Let k = b - 1. With exact scale s = A/6,
`R*(b) := sup_{v != 0} ||v - Q(v)||^2/||v||^2 = max_j k h_j^2 / (36 + k mu_j^2) = max{ k/(36+25k), k/(576+k) }`.
The first term wins iff k <= 22, that is b <= 23. The sup is attained, and the maximisers (up to sign,
permutation and positive scaling) are:
* b <= 23: v = (6, 5, 5, ..., 5), with every non-amax entry at the tie point 5 between 4 and 6;
* b >= 24: v = (6, .25, ..., .25), with every non-amax entry at the tie point between 0 and 0.5.

R*(16) = 5/137 = 0.036496350365, R*(32) = 31/607 = 0.051070840198 (R*(8) = 7/211, R*(64) = 7/71; R* -> 1 as b -> inf).

*Proof.* Q is positively 1-homogeneous, so set s = 1: one entry has |v| = 6 with zero error, and t_i = |v_i| lies in [0,6].
The ratio is R(t) = sum e(t_i) / (36 + sum t_i^2). Let lambda* = sup R; lambda* < 1 because e(t) <= t^2 (0 is in G).
By Dinkelbach, lambda <= lambda* iff sup_t sum_i phi_lambda(t_i) >= 36 lambda, where phi_lambda(t) = e(t) - lambda t^2.
The sum separates, so a common maximiser t_hat of phi_lambda can be used in every coordinate.

On a cell [g, g'] with midpoint mu:
* On the right half, e is decreasing and lambda t^2 is increasing, so the max is at mu.
* On the left half, phi = (t-g)^2 - lambda t^2 is convex (lambda < 1), so the max is at g or at mu.
  phi(g) = -lambda g^2 <= phi(mu_prev), and phi(0) = 0.

Hence sup_t phi_lambda is either 0 or attained at a midpoint. So R* = max_j max_{0<=k'<=k} k' h_j^2 / (36 + k' mu_j^2),
which is increasing in k', so k' = k. Within each width class the smallest mu dominates (mu = .25, 2.5, 5).
k/(36+25k) > k/(144+25k) always, and k/(36+25k) >= k/(576+k) iff 24k <= 540. Midpoints are ties, and both tie
directions give error h, so the sup is attained for any tie rule. ∎
Check: `worst_case.py` (closed form reproduced to 1e-12 with exact and shared Q; 800k random/snapped blocks
never exceed it).

**(1,8,7)-rounded scale.** s = (A/6)(1+delta) with |delta| <= u/(1+u), so a := A/s lies in
[a_min, 6(1+u)], a_min = 6(1+u)/(1+2u) = 5.976744186. The same Dinkelbach argument, with the amax entry now
carrying error (6-a)^2, gives the supremum at a = a_min:
`R*_187(b) = max_j ((6-a_min)^2 + k h_j^2)/(a_min^2 + k mu_j^2)`: **0.036522416990 (b=16), 0.051462925780 (b=32)**.
This is a supremum: delta -> u/(1+u) is approached but not attained. The best attained case (A/6 = 1+3·2^-8, an
RNE tie that rounds up) gives 0.0365222 / 0.0514598.

**Rotated pipeline [PROVED].** ||x - x_hat||^2/||x||^2 = sum_B err_B / sum_B ||y_B||^2 <= max_B err_B/||y_B||^2 <= R*(b).
Since x -> y is a bijection for each D, an adversary who knows D attains R*(b) exactly with
x = D H y*/sqrt(n), where y* tiles the worst block (checked: n=1024, b=16 and n=4096, b=32 to 1e-12).
Rotation cannot make the worst case worse.

**Oblivious adversary (D unknown).** Here sup_x E_D[ratio] <= R*(b).
* *Proposition [PROVED]:* for x = e_0 + e_1/11 (any n >= b >= 2), **every** D gives ratio exactly 1/61 = 0.016393.
  Proof: y_i = (d_0 + d_1 (-1)^{i mod 2}/11)/sqrt(n), so every aligned block holds b/2 entries of magnitude
  12/(11 sqrt(n)) and b/2 of magnitude 10/(11 sqrt(n)). The second group sits at t = 5, a tie, giving error
  1/(36+25) per pair.
* A hill-climb over x in R^16, with the exact expectation over all 2^15 sign patterns, found
  E_D ratio = **0.01925** [NUM] (`oblivious.py`). Zero-padded, this x embeds in any n >= 16.
* So 0.01925 <= sup_x E_D ratio <= 0.0365 for b=16. The exact value is open.

## 2. Sub-Gaussianity, an exact block reduction, and the Gaussian limit

**Lemma 2.1 [PROVED].** y_i = sum_j eps_j x_j / sqrt(n) with eps_j = H_ij d_j i.i.d. Rademacher. Then
E exp(lambda y_i) = prod_j cosh(lambda x_j/sqrt(n)) <= exp(lambda^2 ||x||^2/(2n)) (Hoeffding), and E y_i^2 = ||x||^2/n exactly.
Coordinates are **not** uncorrelated in general: Cov(y) = H diag(x^2) H / n.

**Theorem 2.2 (exact block reduction) [PROVED].** Let b | n, both powers of 2, with blocks aligned. Sylvester
gives H_n = H_{n/b} ⊗ H_b, that is H_n[rb+p, cb+q] = H_{n/b}[r,c] H_b[p,q]. Block r is
y_{B_r} = H_b z^(r)/sqrt(n) with z^(r)_q = sum_c H_{n/b}[r,c] d_{cb+q} x_{cb+q}. These are independent across q, and by
symmetry of d each z^(r) has the law of z, z_q = sum_c eps_{c,q} x_{cb+q}. With exact scale, err(c y) = c^2 err(y), hence for every n

  `E_D ||x - x_hat||^2 / ||x||^2 = E err_b(H_b z) / E||H_b z||^2`,  where E||H_b z||^2 = b ||x||^2.

The whole n-dimensional pipeline is therefore a b-dimensional problem driven only by the residue-class
sums of x mod b, with energies w_q = sum_c x_{cb+q}^2. Check (`mc_pipeline.py`): full pipeline and reduced
formula agree within MC error for 7 input families at n = 1024, 4096, 32768.

Consequences:
* x supported on one residue class gives y_B proportional to the all-ones vector, so the error is **exactly 0**.
* x ~ N(0, I_n) gives y ~ N(0, I_n) for every D, so rotation is exactly neutral in distribution.

**Corollary 2.3 (Gaussian limit) [PROVED, qualitative].** Suppose w_q/||x||^2 -> 1/b for all q and
max_j x_j^2/||x||^2 -> 0. Then E_D ratio -> kappa_G(b) := E err(g)/E||g||^2, g ~ N(0, I_b).

*Proof.* Lindeberg gives z/||x|| => N(0, I_b/b), so H_b z/||x|| => N(0, I_b). err is continuous off a Gaussian-null
set (ties, amax ties). err(y) <= R*||y||^2 and sup E||z||^4/||x||^4 < inf (sub-Gaussian), which gives uniform
integrability. ∎

For general limits w the value is E err(H_b g_w)/E||H_b g_w||^2 with g_w ~ N(0, diag w). **Uniform w is not
the worst case** [NUM]: Dirichlet or geometric w give 0.0091 to 0.0092 (b=16) and up to 0.0106 (b=32). Support on
2 residues gives 0.0022 (`oblivious.py`).

**kappa_G by quadrature [PROVED formula; value to 16 digits].** Let f = 2 phi, F = 2 Phi - 1 (half-normal), s = m/6,
G_a(t) = (1+a^2) Phi(t) + (2a - t) phi(t), the antiderivative of (t-a)^2 phi. Then
`kappa_G(b) = (b-1) ∫_0^inf f(m) F(m)^{b-2} J(m) dm`, `J(m) = sum_{g in G+} 2[G_{sg}(s·hi_g) - G_{sg}(s·lo_g)]`
(conditioning on the amax order statistic M = m; the other b-1 values are i.i.d. half-normal on [0,m]).
`kappa_gauss.py` (mpmath, 30 and 40 digits, identical):

| b | kappa_G(b) exact scale | E[amax^2] | MC, exact Q (2e5 blocks) | MC, shared (1,8,7) Q |
|---|---|---|---|---|
| 16 | **0.008863117222184125** | 4.5494756786 | 0.008863 ± 1.1e-5 | 0.008864 ± 1.1e-5 |
| 32 | **0.01022044889272736** | 5.7095053033 | 0.010208 ± 0.8e-5 | 0.010208 ± 0.8e-5 |

With the (1,8,7)-rounded scale and a log-uniform block scale, kappa grows by a relative 1e-4 on the same samples
(`opt_scale.py`) [NUM].

**Finite-n honesty.** I have no rate for E_D ratio -> kappa_G. err is discontinuous, so Berry-Esseen does not
apply directly. The only unconditional bound is R*(b). The natural sub-Gaussian route bounds e(t) <= alpha t^2 + beta
(the LP optimum is alpha = 5/133 = 0.0376, beta = 8/133 = 0.0602) and E max y_i^2 <= C_b sigma^2 (C_16 ≈ 8.7, C_32 ≈ 10.3).
It gives 0.052 (b=16) and 0.055 (b=32), which is **weaker than R***. Inputs with few nonzeros make y lattice-valued,
so finite-n values anywhere in [0, 0.019+] occur (Section 1).

## 3. MSE-optimal scale [PROVED algorithm; gains NUM]

**Theorem 3.1.** For a = |v| != 0, L(s) = sum_i (a_i - s RN_G(a_i/s))^2 on (0, inf) has these properties:
(i) It is continuous and piecewise quadratic, with breakpoints S = {a_i/mu_j}, at most 7b of them. On each
piece, L = A - 2Bs + Cs^2 with A = ||a||^2, B = sum a_i q_i, C = sum q_i^2.
(ii) Each breakpoint is a strictly concave kink: when a_i/s crosses mu between g < g', the one-sided
derivatives jump by -2 s h (g + g') < 0.
(iii) Hence every local minimiser is interior to a piece and equals B/C. The global minimiser s* lies in
(0, 4 A_max), because L = ||a||^2 for s >= 4 A_max and L(A_max/6) <= R*||a||^2 < ||a||^2. L is continuous at
breakpoints because both branches give error s h.

**Algorithm.**
1. Sort the 7b breakpoints. Start with q = 6 for every nonzero a_i (B = 6 sum a, C = 36·nnz).
2. Sweep upward; each breakpoint lowers one q_i by one grid step (dB = a_i(g - g'), dC = g^2 - g'^2).
3. On each piece take v = clip(B/C, piece) and keep min A - 2Bv + Cv^2.

Cost: O(7b log(7b)) comparisons plus about 6·(7b+1) flops (112 breakpoints at b=16); memory 7b scalars.

*Discrete scale format* with p significant bits (E8M0: p=1; E4M3-like: p=4, exponent range ignored; (1,8,7): p=8):
L is convex on each piece, so the format optimum is among the two format neighbours (floor_p, ceil_p) of the
clipped vertex, for every piece. That is at most 2(7b+1) O(1) evaluations.
Check (`opt_scale.py`): vs a 2e5-point grid, max(L_alg - L_brute) = -3e-14 (exact); vs exhaustive enumeration of
format values, <= 2e-13 for all three formats.

**Gaussian blocks** (2e5 blocks, log-uniform block scale; kappa = E L/E||v||^2; SE about 0.15%):

| scale rule | b=16 kappa | /amax-exact | b=32 kappa | /amax-exact |
|---|---|---|---|---|
| amax/6 exact | 0.008856 | 1 | 0.010209 | 1 |
| RN_(1,8,7)(amax/6) | 0.008857 | 1.0001 | 0.010210 | 1.0001 |
| RN_E4M3(amax/6) | 0.009047 | 1.022 | 0.010318 | 1.011 |
| RN_E8M0(amax/6) | 0.018745 | 2.117 | 0.016895 | 1.655 |
| OCP E8M0 floor (2^(floor log2 amax - 2)) | 0.013788 | 1.557 | 0.013454 | 1.318 |
| **optimal, exact real** | **0.006088** | **0.6875** | **0.007830** | **0.7669** |
| optimal, (1,8,7) | 0.006091 | 0.6878 | 0.007832 | 0.7672 |
| optimal, E4M3 | 0.006596 | 0.7448 | 0.008258 | 0.8089 |
| optimal, E8M0 | 0.012044 | 1.360 | 0.012526 | 1.227 |

On these blocks, s*/(amax/6) has median 1.03 and 5–95% range [0.91, 1.57] (b=16).

**Worst case.**
* The ratio L(amax/6)/L(s*) is unbounded. Example: v = (4, 3, ..., 3) gives L(s*=1) = 0, while amax/6 maps 3 to
  4.5, which rounds to 4, giving error (1/3)^2 per entry.
* sup_v L(s*)/||v||^2 lies between a [NUM] lower bound and R*(b). The two-level family (1, t, ..., t) gives
  **0.024166 (b=16, t = 0.0406)** and **0.046436 (b=32)** (`worst_opt.py`). The upper bound R*(b) is
  0.0365 / 0.0511. The exact value is open.

## 4. When does rotation hurt?

Exact criterion (from Theorem 2.2) [PROVED]: rotation hurts in expectation iff
`||x - Q(x)||^2/||x||^2 < E err(H_b z)/E||H_b z||^2`. In the equidistributed, delocalised limit the right side is
kappa_G(b), so rotation hurts iff the unrotated relative MSE is below 0.00886 (b=16) / 0.01022 (b=32).

| input (b=16) | unrotated | rotated E_D | verdict |
|---|---|---|---|
| e_0 + e_1/11 (any n) [PROVED] | 5.69e-5 | **1/61 = 0.016393 for every D** | ×288 worse |
| constant abs(x_i) (exact on grid) | 0 | 0.00886 (n = 1024..32768) | hurts, + kappa_G |
| cos(2 pi 3 i/n), n=32768 | 2e-5 | 0.00886 | ×400 worse (smooth data) |
| x on grid, e.g. on {0, ±.5s, ..., ±6s} | 0 | > 0 | hurts |
| x ~ N(0,I) | 0.00892 | 0.00885 | exactly neutral in law |
| uniform[-1,1] | 0.0102–0.0104 | 0.00887 | helps by 15% |
| residue-0-supported x | 0 | 0 | neutral |

The excess sup_x (E_D ratio(y) - ratio(x)) is at least 1/61 - 5.69e-5 = 0.016336 (proved, via e_0 + e_1/11) and at
most R*(b). Heavy-tailed or outlier inputs are where rotation helps; smooth, sparse-few-level, or on-grid inputs
are where it hurts.

## 5. Adjoints (gate 1) [PROVED; FD-checked in `adjoint_blocks.py`, `adjoint.py`]

(a) Linear part: T = H D/sqrt(n) is orthogonal and T^T = D H/sqrt(n) (H symmetric). Check: <Tx,w> - <x,T^T w> = 2e-14.

(b) Correction to the brief: with an exact real amax scale, Q is **not** piecewise constant. It is positively
1-homogeneous and piecewise **linear**. Locally (no ties, unique argmax j*), Q(v) = (sgn(v_j*) v_j*/6) q with q
fixed, so per block:

  `DQ(v) = (1/6) q sgn(v_j*) e_j*^T` (rank one; Euler identity DQ(v) v = Q(v)),

and the pipeline VJP is `x_bar = T^T DQ(Tx)^T T x_hat_bar`: in y-space each block's cotangent lands on its
amax coordinate as sgn(v_j*) (q·y_bar_B)/6. Check: max error 6.6e-13.

With the (1,8,7)-rounded scale, s is piecewise constant and **DQ = 0 a.e.**: 0 of 64 blocks changed under a
1e-9 perturbation.

(c) STE (RN_G treated as the identity): with exact scale nothing saturates, so `x_bar = T^T T x_hat_bar = x_hat_bar`
exactly. With the (1,8,7) scale and a clipping STE, x_bar = T^T M T x_hat_bar, where
M = diag(1{abs(y_i) <= 6s}). M can only exclude entries with abs(y_i) in (6s, 6s(1+u)].

(d) Optimal scale. Where s* is unique, sign(y), q and the active piece are locally fixed (Theorem 3.1(iii)
puts s* strictly inside a piece, so no y_i/s* is a tie). There Q*(v) = (u·v)u with u = sgn(v)⊙q/||q||, so
`DQ* = u u^T` (an orthogonal projector) and V(v) := min_s L = ||v||^2 - (u·v)^2. Hence (envelope theorem,
here by direct computation)

  `grad_x min_s L(Tx, s) = 2 T^T (y - Q*(y)) = 2 (x - x_hat*)`.

Check: max error 2.6e-12 for u u^T and 3.9e-11 for the gradient. The amax-scale MSE gradient
2(y-Q) - 2 DQ^T(y-Q) was also checked (FD 6.6e-10). For the optimal scale the second term vanishes because
q ⊥ (y - Q*).

## 6. FWHT in (1,8,7) storage with fp32 accumulation [bound PROVED; tightness NUM]

**Lemma 6.1.** For (1,8,7) numbers a, c (no overflow/underflow), RN_8(fl_32(a ± c)) = RN_8(a ± c).
*Proof.* If the exponent gap d <= 15, a ± c fits in d+9 <= 24 bits and is exact in fp32. If d >= 16,
|c| < 2^(e_a-15) while the (1,8,7) half-spacing around a is >= 2^(e_a-9). So both a ± c and its fp32 rounding lie
strictly within half an ulp of a and round to a. ∎ (Also asserted for every butterfly in `fwht187.py`.)
So each butterfly output is (a ± c)(1+delta), |delta| <= u.

**Theorem 6.2 (model A: every stage stored in (1,8,7)).** Let x_tilde = RN_8(x) and m = log2 n.
With stages S_k (S_k^T S_k = 2I), the relative error eta_k := ||w_hat_k - w_k||/(2^(k/2)||x||) satisfies
eta_k <= (1+u) eta_(k-1) + u, with eta_0 <= u. Hence

  `||y_hat - y||/||y|| <= (1+u)^(m+1) - 1` for m even (normalisation 2^(-m/2) is exact),
  `<= (1+u)^(m+2)(1+u_32)^2 - 1` for m odd (an extra fl_32(1/sqrt 2) multiply and rounding).

The shared `rn_1_8_7` double-rounds float64 input through fp32, so replace eta_0 <= u by u + u_32(1+u).

**Model B (bf16 input and output, fp32 internal):** `<= (1+u)^2 (1+u_32)^(m+2) - 1 ≈ 2u = 0.0078`.

| n | m | A observed max/mean | A bound | sqrt(m+1)·u | B observed max | B bound |
|---|---|---|---|---|---|---|
| 1024 | 10 | 0.00626 / 0.00585 | 0.0438 | 0.0130 | 0.00243 | 0.00783 |
| 4096 | 12 | 0.00656 / 0.00642 | 0.0520 | 0.0141 | 0.00242 | 0.00783 |
| 16384 | 14 | 0.00699 / 0.00691 | 0.0602 | 0.0151 | 0.00237 | 0.00783 |
| 32768 | 15 | 0.00734 / 0.00731 | 0.0685 | 0.0156 | 0.00237 | 0.00783 |

The observed error grows like sqrt(m+1)·u·0.47 (random-walk behaviour; [NUM], no probabilistic theorem proved), so the
worst-case bound is pessimistic by about 7–9x. Effect on the pipeline: rel MSE goes 0.008943 → 0.008973 (n=1024,
b=16) and 0.010204 → 0.010249 (n=16384, b=32). That is an additive increase of about eta^2 ≈ 3–5e-5, under 0.6%
of kappa. The rigorous composite bound is ||y - Q(y_hat)|| <= (eta + sqrt(R*)(1+eta))||y||.

## 7. Constants

| quantity | b=16 | b=32 |
|---|---|---|
| R*(b), exact scale (sup = max) | 5/137 = 0.036496350365 | 31/607 = 0.051070840198 |
| maximiser | (6, 5^15) | (6, .25^31) |
| R*_187(b) (supremum) | 0.036522416990 | 0.051462925780 |
| kappa_G(b) | 0.008863117222184 | 0.010220448892727 |
| oblivious lower bound | 1/61 = 0.016393 (proved), 0.01925 (found) | 1/61 (proved) |
| optimal-scale Gaussian kappa / ratio to amax | 0.006088 / 0.6875 | 0.007830 / 0.7669 |
| optimal-scale worst case | in [0.024166, 0.036496] | in [0.046436, 0.051071] |
| FWHT bf16-storage bound (m=15) / observed | 0.0685 / 0.0073 | same |

## 8. Not proven / open

1. No rate of convergence to kappa_G at finite n. Uniform residue energy is not the worst Gaussian limit;
   sup_w is open (≥ 0.0092 / 0.0106 numerically).
2. The exact oblivious worst case sup_x E_D ratio, now in [0.01925, R*].
3. The exact worst case with the optimal scale (between the two-level lower bound and R*).
4. Optimal-scale gains and (1,8,7)/E4M3/E8M0 kappa values are Monte Carlo only (SE about 0.15%).
5. sqrt(m) growth of the FWHT rounding error is empirical. E4M3 is modelled as p=4 with unbounded exponent.

Follow-ups suggested for FRONTIER_QUEUE: (i) a Berry–Esseen-type rate for the discontinuous
block-error functional via smoothing over ties; (ii) a closed form for sup_w of the Gaussian limit and the
oblivious worst case; (iii) an optimal-scale + rotation joint minimax (does s* plus random D beat the 1/61 construction?).

## 9. Cross-check with h2-numerics (`verify/h2_hadamard_e2m1_ref.py`, `benchmarks/h2_hadamard/RESULTS.md`)

* **Tie rule.** The reference uses OCP ties-to-even codes (0.75 -> 1, 2.5 -> 2, 5 -> 4, ...). My scripts use ties
  toward smaller magnitude, and the shared quantiser ties toward -inf. All theorems above depend only on |error|,
  which is identical at a tie (h_j) under every tie rule, so R*(b), R*_187(b), kappa_G and Theorem 3.1 are
  unchanged. Only which code a tie maps to differs.
* **Matching numbers.** Their 2^22-sample kappa: amax_exact 8.863e-3 / 1.0216e-2, against 8.8631e-3 / 1.02204e-2
  here. amax_187 8.864e-3 matches. Their amax/mse_opt_exact ratio 1.456 / 1.305 equals 1/0.6875 and 1/0.7669 here.
  Their FWHT max of 0.12–0.16 m u and mean of 0.46–0.48 sqrt(m) u are consistent with Section 6.
* **Different E8M0 rule.** Their amax_e8m0 is s = 2^ceil(log2(amax/6)) (no saturation): kappa 1.2703e-2 (b=16).
  My "RN_E8M0" row rounds amax/6 to the nearest power of two in linear distance, which allows heavy saturation,
  and is a worse rule. Their OCP floor-2 value of 1.386e-2 matches my 1.3788e-2 within MC error.
* **Their additions** (numerical): four_over_six (the better of amax/6 and amax/4) gives 7.396e-3 / 9.262e-3,
  capturing 53% / 40% of the optimal-scale gain. Full RHT is worse than no rotation for t3/t5/Laplace at b=16
  (x1.07–1.13) and for outlier channels (x1.4–2.5). Both fit the Section 4 criterion: the unrotated relMSE is
  below kappa_G. A per-block choice between no rotation and a size-b RHT (1 bit per block) gives 0.79x the
  per-tensor best on Gaussian data.

**Status at close (priority change):** H2 stopped here. Items in Section 8 are NOT done. A suggested follow-up
from h2-numerics is best-of-K encodings per block at log2 K bits.
