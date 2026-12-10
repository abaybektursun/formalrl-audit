# HUNT-D1 — adversarial audit of the D1 one-pass / pass-count claims (coord1)

Auditor: `hunt-d1`. Scripts + printed outputs: `/workspace/claude-work/scratch/coord1/hunt-d1/` (each < 6 s wall,
fixed seeds). Status tags: **PROVED** (proof written here), **NUM** (verified numerically; precision stated),
**SKETCH** (argument outlined, not fully written), **OPEN**.

## 0. Verdicts

| claim | verdict | one-line reason |
|---|---|---|
| C1 classification | **SURVIVED after repair** (3 gaps, all repaired; statement sharpened) | Thm 1 below; lead's sketch has a false sub-claim, a mis-applied theorem and does not cover TV |
| C1 "if" + dimension count | **SURVIVED, strengthened** to an exact minimal-dimension formula | Thm 2: k_min = deg lcm(P_g(z), z(z-1)) |
| C2 no exact one-pass JSD | **SURVIVED** (PROVED in the continuous-state model; no exact trick exists) | ell is not entire; kernel rank infinite |
| C2 "two passes sufficient" | **SURVIVED** (NUM 1.2e-15) but **precision hazard found** | sec.-3 formula has relative error ~u/JSD when p≈q |
| C3 third pass for per-coordinate cotangents | **SURVIVED** in the write-once / O(1)-state model (PROVED), **refined** | hbar and Abar are exact in TWO passes; per-coordinate outputs need 3 passes or N stored M-vectors |
| C4 KL=3, alpha=3, exp(-kappa H)KL=4 | **SURVIVED, PROVED** | Thm 2 + Prop. 4, rank certificates |

Nothing was refuted outright. The repairs/refinements that change what the coordinator can write down are in 2.1, 3, 4.3, 4.4, 5.2, 5.4.

## 1. Notation and model

Box B = (-tau,tau)^2, coordinates (x_i,y_i) in B, p = softmax(x), q = softmax(y), Z_p = sum e^{x_i}, Z_q = sum e^{y_i}.
Put w_i = e^{y_i}, sig_i = x_i - y_i in I := (-2tau,2tau), s = log(Z_p/Z_q), g(v) := f(e^v). Then p_i/q_i = e^{sig_i - s} and

    D_f = (1/Z_q) sum_i w_i g(sig_i - s).                                   (1.1)

For a multiset A write G_A(s) := sum_{i in A} w_i g(sig_i - s). For prefix A and suffix B

    D_f(A u B) = [G_A(s) + G_B(s)] / (Z_q^A + Z_q^B),   s = log((Z_p^A+Z_p^B)/(Z_q^A+Z_q^B)).      (1.2)

So the suffix sees the prefix only through (Z_p^A, Z_q^A, G_A restricted to the reachable s) — the lead's question
"does the suffix contribute terms depending on the prefix only through the Z^A's" is answered YES by (1.2).
A ~ A' ("interchangeable") means D(A u B) = D(A' u B) for every finite suffix B in the box.
State model: phi(prefix) in R^k, continuous on prefixes of each fixed length; A ~/~ A' forces phi(A) != phi(A').
(Order-invariance of phi is never used below; the lower bounds hold for order-dependent states too.)

## 2. C1 — classification

### 2.1 Gaps found in the lead's "only if" sketch

* **G1 (false sub-claim).** "A ~ A' only if Z_p^A = Z_p^A', Z_q^A = Z_q^A'" is FALSE for affine f = a + b t (D_f is the
  constant a+b, every pair of prefixes is interchangeable) and is not justified in the sketch for other f. Consequently the
  proposed family "vary the weights e^{y_j} with x_j - y_j fixed" changes (Z_p^A,Z_q^A) along the family and its pairwise
  non-interchangeability is not established by the sketch. *Repair:* stay inside a fixed-(Z_p,Z_q) slice. That costs two
  parameters, so one needs k+3 (not k+1) linearly independent shifts. (For completeness the sub-claim IS true for every
  non-affine exp-poly f — consequence of Thm 2 — and by the same first-order argument for every non-affine C^2 f, SKETCH.)
* **G2 (mis-applied theorem).** The Anselone–Korevaar/Engert theorem is about subspaces of C(R) invariant under ALL translations.
  Here the functions live on the interval I and only shifts in I are available (box!), so the span is not translation
  invariant on R. *Repair:* Lemma 3 (local version, proved below, no analyticity needed).
* **G3 (scope).** TV has f = |t-1|/2, which is not real-analytic, so the stated theorem does not cover it although the claim
  lists it. *Repair:* Thm 1 is proved for continuous f; the correct box-level criterion is "g is an exponential polynomial
  on (-4tau,4tau)" (for analytic f this is the same as on R, so the softcap box buys nothing; for non-analytic f it matters).
* **G4 (quantifier).** "Finite dimension" must mean k independent of M. For FIXED M every continuous symmetric functional has a
  continuous additive scheme with k = C(M+2,2)-1 (multisymmetric power sums of degree <= M: injective and continuous on the
  compact closed box^M / S_M, hence a homeomorphism onto its image). The fixed-M content of C1 is Cor. 1: k >= M-3.

### 2.2 Lemmas

**Lemma 1 (reachability). PROVED.** Fix a prefix A. (a) Over all finite suffixes B in the box, s(A u B) sweeps all of I = (-2tau,2tau).
(b) Over single-coordinate suffixes it sweeps a nonempty open interval I_A.
*Proof.* For |B| = n, (Z_p^B, Z_q^B) ranges over the connected set (n e^-tau, n e^tau)^2, so s ranges over the open interval with
endpoints log((Z_p^A + n e^{-+tau})/(Z_q^A + n e^{+-tau})), which contains s(A) (mediant inequality) and tends to (-2tau,2tau) as n -> inf. ∎

**Lemma 2. PROVED.** If Z_p^A = Z_p^A' and Z_q^A = Z_q^A', then A ~ A' iff G_A = G_A' on I. (Immediate from (1.2) and Lemma 1.)

**Lemma 3 (local finite translation-span => exponential polynomial). PROVED.** Let g be continuous on (-4tau,4tau) and
V := span{ g(sig - .)|_I : sig in I } inside C(I). If dim V = n < inf then g solves a constant-coefficient linear ODE of order <= n on
(-4tau,4tau), i.e. g is an exponential polynomial there. Conversely an exp-poly of order n gives dim V <= n.
*Proof.* Take a basis phi_1..phi_n of V and write g(sig - s) = sum_j a_j(sig) phi_j(s) (s, sig in I). Choose test functions
rho_1..rho_n in C_c^inf(I) with R = [int phi_j rho_i] invertible (possible: otherwise some nonzero combination of the phi_j is
orthogonal to all test functions, hence zero). Then sum_j R_ij a_j(sig) = (g * rho_i)(sig) is C^inf in sig, so every a_j is C^inf on I,
so sig -> g(sig - s) is C^inf for each s, so g is C^inf on I - I = (-4tau,4tau), and d^r/dsig^r gives g^(r)(sig - .)|_I = sum_j a_j^(r)(sig) phi_j in V.
V' := span{g^(r)(sig - .)|_I : r >= 0, sig in I} is a finite-dimensional space of smooth functions closed under d/ds; by Cayley–Hamilton
the characteristic polynomial P of d/ds on V' annihilates V', i.e. P(-D) g = 0 on sig - I for every sig in I, i.e. on (-4tau,4tau). ∎

### 2.3 Theorem 1 (classification, repaired). PROVED.

Let f be continuous on (0,inf), g = f o exp. Equivalent:
 (i) some k, continuous T: B -> R^k and F with D_f = F(sum_i T(x_i,y_i)) for all M >= 1 and all inputs in B^M;
 (ii) some k and a continuous-state one-pass scheme of dimension k valid for all M;
 (iii) g coincides on (-4tau,4tau) with an exponential polynomial, i.e. f(t) = sum c t^a (log t)^j (complex a in conjugate pairs)
       for t in (e^-4tau, e^4tau).
For real-analytic f, (iii) holds iff f is such a combination on all of (0,inf).

*Proof.* (iii)=>(i): all arguments sig_i - s lie in (-4tau,4tau); expand (sig - s)^j binomially and e^{a(sig-s)}, cos/sin(b(sig - s))
by the addition theorems; statistics e^{y + a sig} sig^l {cos,sin}(b sig) (Thm 2 gives the exact count). (i)=>(ii) trivial.
(ii)=>(iii): assume (iii) fails. By Lemma 3, dim V = inf, so there are sig_1..sig_m in I, m = k+3, with g(sig_j - .)|_I linearly
independent. Put w^_j = e^{-sig_j/2} (so (x_j,y_j) = (sig_j/2, -sig_j/2) in B) and let
 W := { w near w^ : sum w_j = sum w^_j, sum w_j e^{sig_j} = sum w^_j e^{sig_j} },
a relatively open piece of an (m-2) = (k+1)-dimensional affine subspace (the two constraints are independent because the sig_j are
distinct). Prefixes A_w := {(log w_j + sig_j, log w_j)} lie in the box and share (Z_p, Z_q). For w != w' in W,
G_{A_w} - G_{A_w'} = sum (w_j - w'_j) g(sig_j - .) is not identically 0 on I, so by Lemmas 1–2 some suffix separates them, so
phi(A_w) != phi(A_w'). Thus w -> phi(A_w) is a continuous injection of an open subset of R^{k+1} into R^k, contradicting
invariance of domain. ∎

**Cor. 1 (fixed M). PROVED.** f real-analytic, not exp-poly, M fixed: any continuous state held after M-1 coordinates has
k >= M-3 (same proof with m = M-1 and single-coordinate suffixes; analyticity makes independence on I equivalent to independence on I_A).

**Cor. 2.** JSD_lam (0<lam<1), triangular discrimination (t-1)^2/(t+1), TV: no finite one-pass scheme. JSD: g(v) = lam v e^v -
(lam e^v + 1 - lam) log(lam e^v + 1 - lam) has branch points at v = log((1-lam)/lam) + i pi(2n+1), not entire. Triangular: pole at v = i pi.
TV: kinks of G_A at s = sig_j, so g(sig_j - .) are independent for distinct sig_j (covered because Thm 1 needs only continuity).

**Scope of the lower bounds (caveat).** T may depend on the coordinate index and on anything known before the pass (h, lam, tau);
nothing in the proof uses uniformity of T. What the proof does use is that the coordinate values still to come are free, i.e. the
scheme must be correct for every weight matrix W. It is an information-theoretic statement about streams, not a statement about
arithmetic complexity for one fixed W.

### 2.4 Numerical evidence (NUM), `c1_c4_dimension.py`
* Part A: generic exp-poly scheme vs dense evaluation, 12 families x 40 trials, M in {1,2,3,7,97,1009,4099}, ragged block
  boundaries, tau in {1,5,15}, box-corner spikes: max error 1.1e-14 (relative to max(1,|D|)).
* Part D (explicit collision, tau = 5): two 11-coordinate prefixes agreeing to 4e-15 on the 8 statistics
  Z_q, Z_p, sum e^y sig, sum e^x sig, sum e^{(x+y)/2}, sum e^{2x-y}, sum e^x sig^2, sum e^y sig^2. After appending the same 3-coordinate
  suffix: KL, reverse KL, Jeffreys, chi^2, Hellinger, t log^2 t agree to <= 4.4e-16, but JSD_0.5 differs by 4.606e-07, JSD_0.1 by
  3.234e-08, triangular by 1.008e-05, TV by 1.207e-03.

## 3. Exact minimal dimension (C1 dimension count, C4)

**Theorem 2. PROVED.** Let g be an exponential polynomial (on (-4tau,4tau)), f not affine in t. Let V_g = span of translates of g
(dim = degree of the minimal annihilating polynomial P_g(z) of g), W := V_g + span{1, e^v}, K := dim W = deg lcm(P_g(z), z(z-1)).
Then (a) T_j(x,y) = e^y h_j(x-y), h_1..h_K a basis of W, is an additive scheme of dimension K, and (b) every continuous-state
scheme has k >= K. So k_min = K exactly (additive and general-state alike).

| f | P_g | K | statistics |
|---|---|---|---|
| KL t log t | (z-1)^2 | 3 | Z_p, Z_q, sum e^x (x-y) |
| reverse KL -log t | z^2 | 3 | Z_p, Z_q, sum e^y (x-y) |
| alpha: t^alpha, alpha not in {0,1} (Tsallis, Renyi, Hellinger) | z-alpha | 3 | Z_p, Z_q, sum e^{alpha x+(1-alpha) y} |
| chi^2 (t-1)^2 | z(z-1)(z-2) | 3 | Z_p, Z_q, sum e^{2x-y} |
| Jeffreys (t-1) log t | z^2 (z-1)^2 | 4 | Z_p, Z_q, sum e^x(x-y), sum e^y(x-y) |
| t log^2 t ; log^2 t ; sqrt(t) log t ; (t-1)^3 | | 4 | |
| t^2 log t - 3 sqrt(t) | (z-2)^2 (z-1/2) | 5 | |

*Proof of (b).* Sigma = sum_i w_i h(sig_i) in R^K, D = F(Sigma) with F(Sigma) = G_Sigma(c)/Z_q(Sigma), c = Z_q/Z_p,
G_Sigma(c) = sum_j a_j(log c) Sigma_j (from g(v + sig) = sum_j a_j(v) h_j(sig)). F is real-analytic on the convex cone
{Z_p>0, Z_q>0} and homogeneous of degree 0.
Step 1 (reachable sets are open): pick K points sig_i with [h_j(sig_i)] invertible; varying the K weights gives an open set of Sigma.
Step 2 (collision => null direction): if A ~ A' and delta := Sigma^A - Sigma^A' != 0 then F(X + delta) = F(X) on an open set, hence
(analyticity, convex domain) wherever both sides are defined; by homogeneity F(X + eps delta) = F(X/eps + delta) = F(X/eps) = F(X)
for all eps > 0, so d_delta F == 0.
Step 3 (Null-direction lemma: N := {delta : d_delta F == 0} = {0}). Z_q^2 d_delta F = Z_q gamma(v) + (delta_q - e^v delta_p) d_v G_Sigma -
delta_q G_Sigma with v = log c, gamma(v) := G_delta(e^v). For fixed v this is linear in Sigma and vanishes on the hyperplane
Z_q(Sigma) = e^v Z_p(Sigma), hence equals lambda(v) (Z_q(Sigma) - e^v Z_p(Sigma)) for ALL Sigma; evaluate at the point-mass vector h(sig), u := v + sig:

    gamma(v) + (delta_q - e^v delta_p) g'(u) - delta_q g(u) = lambda(v) (1 - e^u)       for all u, v.        (*)

 - delta_p = delta_q = 0: gamma == 0; the a_j belonging to a basis of V_g are independent and the remaining (pure 1 / e^v) basis
   directions are exactly delta_q, delta_p, so delta = 0.
 - delta_p != 0: d_u d_v of (*) gives g'' = kappa e^u, so g = kappa e^u + a u + b, and d_u(*) gives a delta_q = 0. If a = 0, f is affine.
   If a != 0: delta_q = 0 and (*) reduces to a delta_R = a delta_p e^v for all v (delta_R the sum e^y sig component), forcing delta_p = 0. Contradiction.
 - delta_p = 0, delta_q != 0: d_u(*) gives g'' - g' = const e^u, so g = A + B e^u + C u e^u; (*) then gives C delta_S e^v = -C delta_q for all v,
   so C = 0 and f is affine.
Step 4: by Steps 1–3 Sigma^A != Sigma^A' implies A ~/~ A'; the weights-only family of Step 1 is a K-parameter family of pairwise
non-interchangeable prefixes; invariance of domain gives k >= K. ∎

**NUM** (`c1_c4_dimension.py`): Part C — stacked unscaled gradients of F have full column rank K for all 12 families
(smallest sigma_K/sigma_1 = 1.9e-2). Part B — rank certificate: the Jacobian of A -> (D(A u B_1),..,D(A u B_60)) (complex-step
derivatives, 5-coordinate prefix = 10 parameters, tau = 5) has exactly K singular values above 1e-6 sigma_1 and the rest
<= 5e-16 sigma_1, for every family in the table. The rank certificate is itself rigorous: rank dPhi(A_0) = K gives a K-dimensional
slice on which Phi, hence phi, is injective, so k >= K.

**Prop. 4 (entropy-weighted). PROVED.** L = exp(-kappa H(p)) KL(p||q), kappa != 0: k_min = 4 with statistics
(Z_p, Z_q, E_x = sum e^x x, E_y = sum e^x y); H = log Z_p - E_x/Z_p, KL = (E_x - E_y)/Z_p - log Z_p + log Z_q.
*Proof of k >= 4.* Suppose prefixes A, A' give the same L for all suffix statistics (z_p,z_q,e_x,e_y) in an open set of R^4 (open: the
Jacobian of two coordinates is block-triangular with determinants e^{x1+x2}(x2-x1) and e^{y1+x2} - e^{y2+x1}).
d/de_y: e^{-kappa H_A}/(Z_p^A+z_p) = e^{-kappa H_A'}/(Z_p^A'+z_p). d/dz_q: e^{-kappa H_A}/(Z_q^A+z_q) = e^{-kappa H_A'}/(Z_q^A'+z_q).
The ratio gives (Z_q^A+z_q)(Z_p^A'+z_p) = (Z_q^A'+z_q)(Z_p^A+z_p) identically, so Z_p, Z_q agree; then H_A = H_A' gives E_x; then E_y.
So the 4 statistics are determined by the class, and a 2-coordinate prefix gives a 4-parameter injective family. ∎
NUM: rank certificate = 4 (sigma_4/sigma_1 = 1.2e-1, sigma_5/sigma_1 = 9e-17). Extra data point: exp(-kappa H) x Jeffreys has rank 5.

**C4 attack log.** No scheme with fewer statistics can exist with continuous T (proofs above). The only ways under the bound are outside
the model: discontinuous T (a Borel injection of R^2 onto a Q-linearly independent perfect set gives k = 1 for every symmetric
functional — useless numerically), or side information (Z_p known a priori turns KL into k = 2).

## 4. C2 — skew JSD

### 4.1 Exact impossibility: SURVIVED (PROVED via Thm 1 / Cor. 2).
Every "exact trick" inside the model is excluded, including those exploiting |x|,|y| < tau (Thm 1 is box-level) or the fact that only
the final scalar is needed (the lower bound is on any state from which the scalar is computable). ell(v) = log lam + softplus(v - v_0),
v_0 = log(lam/(1-lam)); its shifts are linearly independent (coefficients of e^{ks}, k >= 1, in the expansion at s -> -inf give a
Vandermonde system), so no finite expansion terminates. The sec.-3 two-pass formula is correct: NUM max |J_2pass - J_dense| = 1.2e-15
over 30 trials (M in {1,2,3,97,1009}, tau in {5,15}, lam in {0.5,0.1,0.9,1e-3}); pass dimensions (2, 1) suffice for the value
(pass 2 can accumulate the single statistic -(lam/Z_p) e^x ell - ((1-lam)/Z_q) e^y (ell - v)); (2, 2) when K_p, K_q are needed separately.
Minimality of these two-pass dimensions was not examined.

### 4.2 Singular-value decay of [ell(d_a + s_b)], d, s in [-2tau, 2tau] (`c2_svd_decay.py`, NUM)
400-point Gauss–Legendre grid, sqrt-weight scaling (grid-independent L2 singular values), float64:

| tau | lam | eps-rank 1e-3 | 1e-7 | 1e-12 | fitted sigma_{j+1}/sigma_j | sup-norm error of best rank-r |
|---|---|---|---|---|---|---|
| 5 | 0.5 | 8 | 26 | 50 | 0.600 | r=16: 1.3e-3, 32: 8.6e-7, 48: 5.5e-10 |
| 5 | 0.1 | 8 | 25 | 48 | 0.587 | r=16: 1.2e-3, 32: 4.4e-7, 48: 1.8e-10 |
| 15 | 0.5 | 14 | 62 | 129 | 0.834 | r=32: 1.0e-2, 64: 7.0e-5, 96: 4.1e-7 |
| 15 | 0.1 | 14 | 61 | 127 | 0.831 | r=32: 1.2e-2, 64: 5.7e-5, 96: 2.8e-7 |

KL kernel (d+s): sigma_3/sigma_1 = 5.8e-16 (tau=5), 5.3e-16 (tau=15) — rank 2 exactly. 70-digit mpmath SVD (84-point grid, tau = 5,
lam = 0.5): log10(sigma_j/sigma_1) = -3.53, -5.79, -7.96, -10.08, -12.18, -14.51, -17.71, -19.46 at j = 11, 21, ..., 81 — geometric decay
through and beyond the binary64 floor, never zero. Exact certificate: det[ell(d_a + d_b)]_{10x10} = -8.83e-3 (tau=5, lam=.5), -2.71e-2
(5, .1), -5.52e5 (15, .5), -2.12e5 (15, .1) at 80 digits, all nonzero. Observed ratio is close to (slightly slower than) rho^-2 with
rho = pi/(2tau) + sqrt(1 + (pi/2tau)^2) (0.539 at tau = 5, 0.811 at tau = 15) — OPEN whether that is the exact asymptotic rate.

### 4.3 What C2 does NOT exclude (worth stating next to the theorem)
* **eps-approximate one-pass schemes exist** with dimension growing like tau log(1/eps). Concrete Chebyshev monoid of dimension
  k = 2r (`c2_onepass_approx.py`; P_j = sum e^x T_j(d/2tau), Q_j = sum e^y T_j(d/2tau)); worst-case sup error over s in [-2tau,2tau]:
  tau = 5: r = 32 -> 1.9e-5, r = 64 -> 5.1e-10; tau = 15: r = 64 -> 6.6e-4, r = 128 -> 4.3e-7, r = 256 -> 6.2e-11. The SVD-optimal
  rank is about half of that (table above).
* **Anchored schemes:** if s is known a priori to within +-1 (resp. +-0.1), the eps-rank at 1e-7 drops to 6–7 (resp. 3–4) for both tau.
* **Stationarity lemma (PROVED, new).** Let Jt(s') := -lam sum p_i ell(d_i+s') - (1-lam) sum q_i [ell(d_i+s') - (d_i+s')] with the true
  p, q and a free s'. Then Jt'(s) = 0 at s = log(Z_p/Z_q) (because ell'(d_i+s) = (1-lam) q_i/m_i and sum m_i (1-lam) q_i/m_i = 1-lam), and
  Jt'' = -sum m_i ell''(d_i+s') in [-1/4, 0]. Hence JSD = max_s' Jt(s') and 0 <= JSD - Jt(s~) <= (s~ - s)^2/8.
  NUM: holds for delta in {1e-3,..,3}; observed ratio to the bound 0.21–0.27. Consequences: the value is second-order insensitive to
  errors in Z_p, Z_q, and backprop may treat s as a constant: the path through s contributes exactly zero
  (the paths through the prefactors 1/Z_p, 1/Z_q remain and produce the -K_p, -K_q terms).

### 4.4 Precision hazard found in the sec.-3 formula (NUM, `c3_adjoint_passes.py` part 5)
-(1/Z_p) sum e^x ell(d+s) sums signed terms that cancel to second order when p ≈ q. M = 4099, tau = 5, lam = 0.5, y = x + eps·noise:

| JSD | sec.-3 rel. err binary64 | sec.-3 rel. err binary32 | nonneg-term form binary64 | binary32 |
|---|---|---|---|---|
| 1.2e-3 | 1.6e-14 | 7.6e-7 | 1.8e-16 | 3.6e-7 |
| 1.3e-5 | 1.6e-12 | 1.5e-4 | 0 | 5.3e-8 |
| 1.2e-7 | 1.7e-10 | 3.0e-2 | 0 | 1.1e-7 |
| 1.3e-9 | 1.5e-8 | 11 (value 1.6e-8 instead of 1.3e-9) | 0 | 4.9e-6 |
| 1.2e-13 | 1.4e-4 | 8.7e4 | 2.0e-16 | 2.5e-3 |

Fix (same two passes, same statistics count): KL(p||m) = (1/Z_p) sum e^x psi((1-lam) expm1(v)), KL(q||m) = (1/Z_q) sum e^y psi(lam expm1(-v)),
psi(z) = z - log1p(z) >= 0 (series for small |z|), v = d + s; every term is nonnegative. The residual binary32 error at tiny JSD comes
from s = log Z_p - log Z_q (absolute error ~u |log Z|); it needs a compensated s (e.g. s = -log1p(sum e^x expm1(y-x) / Z_p)) — handed
to the precision analyst, not analysed here. Also: the naive log(lam + (1-lam) e^v) overflows in binary32 for v > 88.7, i.e.
tau >= 22.2; the stable form max(log lam, v + log(1-lam)) + log1p(e^{-|v-v_0|}) is fine (tested at v = 90).

## 5. C3 — passes for exact cotangents

Closed form (NUM vs complex-step, max error 5.9e-17): xbar_i = lam p_i [log(p_i/m_i) - K_p], ybar_i = (1-lam) q_i [log(q_i/m_i) - K_q],
K_p = KL(p||m), K_q = KL(q||m).

### 5.1 Necessity in the write-once model: SURVIVED (PROVED)
**Prop. 5.** A streaming scheme whose final pass emits exact xbar_i at the moment coordinate i is visited, carrying a continuous state
of dimension k <= M-9 between passes (bound not optimized), needs at least 3 passes.
*Proof.* Suppose 2 passes with state sigma_1 after pass 1, and let c_1 be the first coordinate of the stream (visited first in pass 2
as well). xbar_1 = Psi(sigma_1, c_1), and K_p = -ell(d_1+s) - xbar_1/(lam p_1), so K_p is a function of (sigma_1, Z_p, Z_q, c_1).
Augment the pass-1 state with the running (Z_p, Z_q) and a copy of c_1: this is a continuous one-pass state of dimension k+4 whose
final value determines K_p. K_p = KL(p||m) is the f-divergence with f = t log t - t log(lam t + 1 - lam), real-analytic and not an
exponential polynomial. Apply the proof of Cor. 1 with c_1 fixed in front, a family of k+7 free prefix coordinates in a fixed-(Z_p,Z_q)
slice (dimension k+5 > k+4) and one suffix coordinate: the augmented state would have to be injective on the family, contradicting
invariance of domain. This needs M >= k+9. (Order-invariance of the state is not used.) ∎

### 5.2 Refinement: hbar and Abar need only TWO passes (attack succeeded on the broad reading of C3)
xbar_i = alpha_i - K_p beta_i with alpha_i = lam p_i log(p_i/m_i), beta_i = lam p_i, both available in pass 2 (they need only s, Z_p).
Every output that is linear in ubar and row-separable can be accumulated as two parts and combined after pass 2:
 hbar^n = h_alpha^n - K^n h_beta^n (2 d-vectors per row), Abar = alpha_LoRA sum_n (g_alpha^n - K^n g_beta^n) h^{nT} with
 g^n = sum_i B_i^T ubar_i^n (2 r-vectors per row). State doubles, pass count drops from 3 to 2.
NUM (`c3_adjoint_passes.py`, N = 13, M = 1009 prime, d = 11, r = 3, ragged blocks): two-pass hbar error 7.9e-17 (scale 1.7e-2),
Abar error 5.7e-17 (scale 2.0e-2); three-pass bbar/W0bar/Bbar errors <= 2.6e-18.
So with frozen W_0, b, B (only A and h receive gradients) exact JSD training needs 2 passes, not 3.

### 5.3 Per-coordinate outputs (bbar, rows of W0bar, rows of Bbar)
The missing term is sum_n K^n (t^n o beta^n) h^{nT} with K in R^N unknown until the end of pass 2. For coordinate i the map
K -> sum_n K^n v_i^n needs the whole vector v_i in R^N. NUM: U_beta = [t_i^n beta_i^n] (1009 x 13) has sigma_N/sigma_1 = 0.128, full
rank N; dropping the K-term gives relative errors 2.45 (bbar) and 1.28 (W0bar), so it is not a small correction. The two exact routes I can
exhibit: (a) third pass over the logits, O(1)-in-M state; (b) two passes plus an M x N store (verified exact to 1.3e-18). I found no
third exact route, but note the limit of what is proved: Prop. 5 covers write-once emission only. For accumulate-then-correct schemes
the "N numbers per coordinate" count assumes the v_i^n are free; they are in fact functions of the stored (w_i, b_i) and h^n, and
recomputing them from W is precisely the third logit pass (NOT PROVED that nothing cheaper exists). An eps-exact two-pass variant exists: pass 1 additionally carries the rank-r monoid of 4.3, giving K~ with
|K~ - K| <= eps before pass 2; emitted xbar_i then has error <= lam p_i eps (dimension numbers in 4.2/4.3).

### 5.4 Model gap the coordinator should state explicitly
"Third pass" means "third evaluation of the logits" only under the literal no-M-vector rule. The outputs bbar (M), Bbar (M x r),
W0bar (M x d) are M-sized anyway. Holding the logits of a block of N_b rows (N_b x M scalars; with N_b <= r no more than Bbar itself)
gives exact value and exact cotangents for ANY divergence with ONE logit GEMM per row. In the sharded reading (D3) each shard can keep
its slice of the current row block, and the pass count becomes a round count: reduce(Z) -> bcast(s) -> reduce(E_p,E_q) -> bcast(K) ->
local cotangents, i.e. 2 reduce + 2 broadcast rounds and no recomputation. The Gate-3 crossover model should compare against this
row-blocked baseline; against it, a 3-pass coordinate-streaming scheme is a 3x GEMM regression that saves N_b·M scalars.

## 6. Edge cases exercised (all pass unless noted)
M = 1 (D = 0 exactly), M = 2, 3; prime M with ragged block boundaries; lam = 0 and lam = 1 (J = 0 exactly; stable ell handles log 0);
lam = 1e-3; box-corner rank-1 spike at tau = 15 (d+s = 25.4: J_2pass = 0.693147180441186 vs dense 0.693147180441188);
tau in {1, 5, 15}; binary32 overflow of the naive ell at tau >= 22.2 (FAILS with the naive formula, inf); p ≈ q (FAILS in relative
accuracy with the sec.-3 formula, table 4.4).

## 7. Kill candidates and follow-ups (for the coordinator to register)
* KILL: "exact one-pass finite-dimensional monoid for JSD_lam / TV / triangular" (D1 item 1 as literally stated) — Thm 1 + Cor. 2;
  executable counterexample `c1_c4_dimension.py` Part D.
* KILL: "exact per-coordinate JSD cotangents in two passes with O(1)-in-M state" — Prop. 5; `c3_adjoint_passes.py` part 3.
* F1 (OPEN): minimal dimension for w(H(p)) D_f(p||q) and general statistics e^{ax+by} x^i y^j — conjecture k_min = dimension of the
  smallest space of such functions containing the generators and closed under (x,y) -> (x+a, y+b); data: exp(-kappa H)KL = 4,
  exp(-kappa H)Jeffreys = 5.
* F2 (OPEN): exact asymptotics of the eps-rank of ell(d+s) on [-2tau,2tau]^2 (observed ratio 0.600 / 0.834 vs rho^-2 = 0.539 / 0.811);
  optimal eps-approximate one-pass monoid and the crossover against a second logit pass (r feature updates per coordinate vs one
  d-dimensional dot product per coordinate).
* F3 (OPEN): relative-error bound for the nonneg-term two-pass JSD with compensated s in binary32 and (1,8,7).
* F4 (OPEN): D3 round lower bound — JSD value needs >= 2 reduce rounds (Thm 1 applies to simultaneous messages a fortiori); exact
  per-coordinate cotangents need the second broadcast.

## 8. Files
* `/workspace/claude-work/scratch/coord1/hunt-d1/c1_c4_dimension.py` (+ `.out`, `.json`) — Parts A–D: scheme check, null directions, rank certificates, explicit collision.
* `/workspace/claude-work/scratch/coord1/hunt-d1/c2_svd_decay.py` (+ `.out`, `.json`) — kernel singular values, mpmath tail, determinant certificates, anchored ranks.
* `/workspace/claude-work/scratch/coord1/hunt-d1/c2_onepass_approx.py` (+ `.out`, `.json`) — eps-approximate one-pass Chebyshev monoid.
* `/workspace/claude-work/scratch/coord1/hunt-d1/c3_adjoint_passes.py` (+ `.out`, `.json`) — two-pass value, cotangents, alpha/beta split, stationarity, cancellation, edge cases.
