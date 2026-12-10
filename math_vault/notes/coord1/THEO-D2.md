# THEO-D2 — top-K teacher + residual tail: minimax reconstruction, I-projections, exact value ranges, gradient bias, (K+1)-bucket monoids

Agent `theo-d2` (coord1 wave 2, problem D2 of `notes/coord1/BRIEF_WAVE2.md` §2). All code and outputs are in
`/workspace/claude-work/scratch/coord1/theo-d2/`. Library: `d2_tail.py` (documented API, §9). Test suite:
`test_d2_tail.py` (37 tests, 1.5 s, `OMP_NUM_THREADS=1 python -m pytest -q test_d2_tail.py`). binary64 unless stated.

**Wave-2 charter update (practical focus).** §§11–14 are the practical deliverables: streaming computation of the
water-filling λ, gradient bias with explicit softcap constants, and a recommendation table at production shapes. §15
cross-checks the coordinator's THM-D2 text. The minimality and impossibility material (E2, E3) is kept only as a record;
no further effort went into it. Under the new charter its only use is a ≤5-line selection argument: uniform-tail JSD needs
2 passes, clipped/bucket JSD needs 1.

## 0. Summary

| # | statement | status |
|---|---|---|
| L0 | Every vertex of the capped simplex Q is a permutation of one vector v* = (c,…,c,f,ℓ,…,ℓ), k* = ⌊(ε−nℓ)/(c−ℓ)⌋ copies of c; v* majorises every r ∈ Q, uniform is majorised by every r ∈ Q | PROVED §1; checked on 50 random Q |
| A1 | Symmetrisation: for a jointly permutation-invariant loss convex in the reconstruction, and any convex permutation-invariant reconstruction class C, a constant vector is minimax. For consistent classes (Σ q̂_T = ε: C = Q or C = {q̂ ≥ 0, Σ = ε}) the minimax reconstruction is the uniform tail. Floor ℓ and cap c cause no trouble because they are the same for all tail coordinates | PROVED §2 |
| A2 | Uniqueness: the uniform tail is the **unique** minimax consistent reconstruction for ℓ1, ℓ2, ℓ∞, KL(q‖q̂), JSD_λ(q,q̂) (and any loss with the "non-constant gradient at v*" property) unless Q is a single point | PROVED §2 (Chebyshev sum inequality); VERIFIED (cvxpy, 5 configs × 5 losses, minimiser = uniform to 2.9e−9, δ-optimal set shrinks ∝ δ) |
| A3 | (a) without the consistency constraint (q̂ ≥ 0 only) | **REFUTED** for ℓ1 (optimal constant = median of v*, e.g. 0: worst case ε instead of 2ε(1−1/n)) and ℓ∞ (optimal = midrange of the coordinate range, e.g. ε/2); TRUE for ℓ2 and generalised KL (optimal constant = ε/n) §2 |
| A4 | p-dependent losses: value error → minimax set is the level set {V(q̂) = midpoint}, not the uniform tail; forward-KL gradient error is p-independent → uniform; reverse-KL gradient error → uniform is **not** minimax | PROVED (value, fwd grad); REFUTED with explicit instance for rev-KL (20.7 % smaller worst case than uniform) §2 |
| B1 | Student-shaped tail εp_T/p_T is the unique joint minimiser of D_f(p‖q̂) **and** D_f(q̂‖p) over consistent q̂, for every strictly convex f; minimum = (K+1)-bucket divergence D_f^{K+1} ≤ D_f(p‖q) for every true q | PROVED §3; VERIFIED (cvxpy, 5 f × 2 orientations × 6 instances) |
| B2 | With cap/floor: the constrained minimiser over Q is the water-filling q̂_j = clip(λp_j, ℓ, c), Σ = ε — the same point for every strictly convex f and both orientations; O(n log n) exact algorithm | PROVED §3; VERIFIED (KKT certificates, 5 f × 2 orientations; cvxpy values agree to 1.7e−9) |
| B3 | Envelope / Danskin: ∇_x D_f^{K+1}(x) and ∇_x min_Q D_f(p(x)‖q) equal the stop-gradient gradients with the (water-filled) student tail | PROVED §3; VERIFIED (central FD, 1.7e−9) |
| B4 | KL chain rule: KL(q‖p) − KL^{K+1}(q‖p) = ε·KL(q_T/ε ‖ p_T/p_T) ≥ 0; KL^{K+1} = (1−ε)·KL(renormalised top-K) + kl₂(ε‖p_T); forward-KL gradient error of the student tail ‖·‖₁ ≤ √(2ε·ΔV) | PROVED §3; VERIFIED (12 realistic rows, identity 5.6e−16, ratio ≤ 0.79) |
| C1 | Exact range of D_f(p‖q) and D_f(q‖p) over Q, every f-divergence (KL, reverse KL, JSD_λ, Hellinger, χ², …): min at the water-filling tail, max at the **anti-sorted vertex** (c on the k* tail coordinates with the smallest p_j, f on the next, ℓ elsewhere) — both f-independent | PROVED §4 (convexity + submodularity rearrangement); VERIFIED (brute force over all vertices, 6 instances × 10 divergences, exact equality) |
| C2 | Midpoint is the unique minimax value estimate, worst-case error = half-width; plug-in uniform and student tails are not | PROVED §4 |
| D1 | Forward KL gradient bias = q̂_T − q_T (p-free). Exact worst cases over Q in ℓ1/ℓ2 (anti-sorted vertex w.r.t. q̂) and ℓ∞ (closed form); ℓ1 ≤ 2(ε−nℓ) ≤ 2ε for every consistent q̂; uniform: closed forms | PROVED §5; VERIFIED (brute force, 30 random Q × 3 q̂, error 1.1e−16) |
| D2 | Reverse KL: bias unbounded as ℓ → 0 (explicit family, ‖b‖₁ ≈ 2p_j(1−p_j)log(q̂_j/ℓ)); with floor ‖b‖₁ ≤ 2Σ_T p_j L_j ≤ 2p_T log(c/ℓ) ≤ 4τ_q p_T, tight up to (1−p_T) | PROVED §5; VERIFIED |
| D3 | JSD_λ: ‖b‖₁ ≤ 2λp_T log(1 + (1−λ)W₁/(λp_T)) ≤ 2(1−λ)W₁ ≤ 4(1−λ)ε, no floor needed; asymptotically tight as p_T → 0 | PROVED §5; VERIFIED (ratio 0.89 at p_T = 1.5e−4) |
| T1 | No reconstruction is simultaneously minimax for forward-KL gradient and value (generic) | PROVED §6 (unique uniform vs midpoint level set); observed in all 18 realistic instances |
| T2 | Realistic trade-off (M = 32768, 18 instances): uniform wins the worst-case forward-KL gradient ℓ1 by only 0.48–2.75 %. The student (water-filled) tail cuts the *actual* forward-KL gradient ℓ1 error by 1.13–4.50× and the reverse-KL one by 1.36–8.31× (JSD 0.83–4.0×, mixed). It cuts the forward-KL value error by up to 29.6× (uniform is marginally better in 1 of 18) | VERIFIED §6 (`realistic.out`) |
| E1 | (K+1)-bucket monoid (Z_T accumulated directly, K gathered logits): commutative, shard-mergeable by an all-reduce of K+1 scalars; exact cotangents x̄_i = P_i(φ_i−φ̄), x̄_j = g₀e^{x_j}; backward needs no communication | PROVED §7; VERIFIED (complex-step, 8.9e−16, 3 ragged shards) |
| E2 | Minimal dimension: K+1 for JSD_λ (and generic f); 3 for bucket KL (both directions) and α-family; 2 for uniform-tail KL | PROVED §7 (JSD: monodromy argument, generic x_I); VERIFIED (rank at 50 digits) |
| E3 | Uniform-tail JSD has **no** finite one-pass summary (block of n_b tail coordinates needs ≥ n_b − 1 numbers) | PROVED §7 (D1 Thm 4 transplanted); VERIFIED (rank n_b at 50 digits for n_b = 4, 6, 8) |
| F | ε = 1 − Σq_I: relative error ≈ u(1−ε)/ε; in (1,8,7) operands it is O(1) already at ε = 1e−4 (×327 wrong at 1e−6). Direct log-tail transmission: ≤ |log ε|·2⁻⁸ in bf16, ~1e−7 in binary32 | VERIFIED §8 (bonus; (f) not in my assignment) |
| X | Tempered water-fill clip(λp^β, ℓ, c) with β fitted on the K revealed pairs: lower forward-KL value error than β = 1 in 6/6 settings but higher forward-KL gradient error in 6/6 | observational (no theorem) §6 |
| P1 | Water-filling λ without sorting: keep the top-m tail logits (+ the minimum tail logit) in the forward pass and solve λ exactly in O(m log m), with a certificate. m = 128 certified **405/405** production records (M ≤ 262144, K ≤ 128). Fallback: safeguarded Newton, mean 1.0–2.1 extra reduction passes, max 4. Bisection needs 28–29 passes; a sort costs 31–51 ms per row (numpy) | PROVED (exactness, monotone Newton); VERIFIED §11 |
| P2 | Clipped-tail monoid: exact D_f(p‖q_I ∪ clip) and its gradient from (Z_T, x_I, top-m, min) in one forward pass + the usual backward pass | VERIFIED (value 1e−13, gradient 1e−14 vs dense) §11 |
| P3 | Explicit-constant gradient-bias bounds. Reverse KL, clipped or uniform tail: ‖b‖₁ ≤ 2p_T(y_(K) + τ_q) ≤ 4τ_q p_T. JSD: 2λp_T log(1 + 2(1−λ)(ε−nℓ)/(λp_T)). The c/ℓ form does **not** hold for the unclipped student tail (instance: 1.729 > 1.335); the corrected constant is log Z_T^q + τ_q (and the student softcap τ_p on the low side) | PROVED; REFUTED (unclipped form) §12 |
| P4 | Training gradients: use the **clipped** student tail. Switch to mix = (clip + uniform)/2 when the computable head-conditional KL exceeds ≈ 0.2 nats (rule tuned on this synthetic study). Never uniform, never renormalised top-K. Clipping is never worse than the unclipped student tail by > 0.5 % and is better by up to 6.4× in rel ℓ2 | VERIFIED §13 (405 records) |
| P5 | Reporting the value: clipped-tail value = certified lower bound (always ≤ truth). Best point estimate: head-transfer KL^{K+1} + ε·KL(q̃_I‖p̃_I), mean abs. rel. error 0.25 vs 0.39 (clip) vs 5.2 (uniform). Never uniform plug-in or midpoint | VERIFIED §13 |
| P6 | Coordinator's uniform-tail ℓ∞ "exact" worst case max(c−ε/n, ε/n−ℓ) overstates when c > ε−(n−1)ℓ (e.g. 0.425 vs exact 0.225); general formula given | REFUTED as stated; fix §15 |

## 1. Setting and the geometry of Q

Tail T (n = M − K coordinates), r := q_T. Known: q_I, ε = 1 − Σ_I q_i, c = min_I q_i, floor ℓ ≥ 0 (ℓ = e^{−τ_q}/Z_q for a softcapped teacher, ℓ = 0 otherwise). Consistent tails: Q = {r : ℓ ≤ r_j ≤ c, Σ r_j = ε} (closure of the exact consistent set; the softcap gives r_j > ℓ strictly, which changes no sup/inf). Nonempty iff nℓ ≤ ε ≤ nc. H_ε := {r ≥ 0, Σr = ε} ⊇ Q. Uniform u = (ε/n)1 ∈ Q always.

**Lemma 0 (PROVED).** Let k* = ⌊(ε−nℓ)/(c−ℓ)⌋ (k* = n if ε = nc), f = ε − k*c − (n−k*−1)ℓ ∈ [ℓ, c], v* = (c^{k*}, f, ℓ^{n−k*−1}).
(i) The extreme points of Q are exactly the permutations of v*. (ii) v* majorises every r ∈ Q and every r ∈ Q majorises u.
*Proof.* (i) A point of a polytope {box} ∩ {one hyperplane} is extreme iff at most one coordinate is strictly inside (ℓ, c) (two free coordinates allow ±(e_a − e_b)). If j coordinates are at c, one at f' ∈ [ℓ, c) and the rest at ℓ, then ε = jc + f' + (n−j−1)ℓ forces j = k*, f' = f (when (ε−nℓ)/(c−ℓ) is an integer the two descriptions coincide). (ii) For r ∈ Q sorted decreasingly, Σ_{j≤k} r_[j] ≤ min(kc, ε − (n−k)ℓ), which are exactly the partial sums of v*; u is majorised by every vector with the same sum. ∎
Consequence: for every Schur-convex φ, max_Q φ = φ(v*), min_Q φ = φ(u). Test `test_greedy_vertex_majorises_Q`.

## 2. (a) Minimax reconstruction

**Theorem A1 (PROVED).** Let C ⊆ R^n be convex and permutation-invariant, L: Q × C → (−∞, ∞] with L(πr, πq̂) = L(r, q̂) for all permutations π and L(r, ·) convex for each r. Put R(q̂) = sup_{r∈Q} L(r, q̂). Then for every q̂ ∈ C, the constant vector q̄ = mean(q̂)·1 ∈ C has R(q̄) ≤ R(q̂). Hence:
(i) if C ⊆ H_ε (consistent reconstructions; e.g. C = Q or C = H_ε), the uniform tail ε/n is minimax;
(ii) if C = R^n_+ and L(·, m1) is convex in r, then R(m1) = L(v*, m1) and the minimax constant is m* ∈ argmin_m L(v*, m1).
*Proof.* R is a supremum of convex functions, hence convex; Q is permutation-invariant, so R(πq̂) = sup_r L(r, πq̂) = sup_r L(π⁻¹r, q̂) = R(q̂). q̄ = (1/n!)Σ_π πq̂ ∈ C (convexity, invariance) and Jensen gives R(q̄) ≤ (1/n!)Σ R(πq̂) = R(q̂). In (i) the only constant in H_ε is u. In (ii) the sup of a convex function over Q is attained at a vertex, all vertices are permutations of v*, and L(πv*, m1) = L(v*, m1). ∎
*Where ℓ and c matter:* only through permutation invariance of Q — they are the same for every tail coordinate. If floors/caps were coordinate-dependent (side information on individual tail tokens), the argument fails. u ∈ Q always, so C = Q is fine.

**Theorem A2 (uniqueness, PROVED).** In the situation of A1(i), suppose L(·, u) is convex in r (so every permutation of v* is a maximiser at u) and g := ∇_{q̂}L(v*, u) exists and is not a constant vector. Then u is the unique minimiser of R on C.
*Proof.* For d ≠ 0 with Σd = 0, R ≥ L(πv*, ·) with equality at u, so R'(u; d) ≥ max_π ⟨∇_{q̂}L(πv*, u), d⟩ = max_π ⟨πg, d⟩ = Σ_i g_[i] d_[i] (both sorted decreasingly) ≥ (1/n)(Σg)(Σd) = 0 by Chebyshev's sum inequality, with equality only if g or d is constant; d constant with Σd = 0 means d = 0. So R'(u; d) > 0 in every feasible direction and, R being convex, R(u + td) ≥ R(u) + tR'(u; d) > R(u). ∎
The gradients at v*: ℓ2²: 2(u − v*); KL(q‖q̂): −v*/(ε/n); JSD_λ(q, q̂): (1−λ)log(u/(λv* + (1−λ)u)); all non-constant iff v* ≠ u iff Q is not a point. ℓ1 (subgradient s = sign(u − v*), which has both signs) and ℓ∞ (an active coordinate can be permuted onto the most negative or most positive d_j) follow the same way with one-sided derivatives. So the uniform tail is the **unique** consistent minimax reconstruction for ℓ1, ℓ2, ℓ∞, KL(q‖q̂), JSD_λ(q, q̂) whenever Q is not a point.

**Verification (VERIFIED NUMERICALLY).** `a_minimax.py` (`a_minimax.out`, 42 s, seed 20261203): exact convex programs min_{q̂∈C} max_{v∈vert(Q)} L(v, q̂) (valid because each L is convex in r), CLARABEL, n ∈ {5,…,8}, 5 (ε, c, ℓ) configurations incl. c ≥ ε, k* = 3, floor ℓ > 0, nearly-singleton Q; losses ℓ2, ℓ1, ℓ∞, KL(q‖q̂), JSD_{1/2}(q,q̂); classes Q and H_ε. Minimiser = uniform to ≤ 2.86e−9 in all 50 programs; R* = R(u) to solver tolerance; the ℓ1 value equals the closed form of §5 to 4e−9 (solver tolerance). Uniqueness (class Q, 2 random directions): the width of {R ≤ R* + δ} shrinks by a factor of 71–120 when δ/R* goes from 1e−3 to 1e−5 in 24 of 25 cases, i.e. linearly in δ — a sharp minimum, as A2 predicts. The exception (JSD, nearly singleton Q, R* = 1.8e−4) shrinks by 13, which is at the solver-tolerance floor.

**A3 (REFUTED as unconstrained statement).** Class U = R^n_+ (reconstruction need not sum to ε), n = 6, ε = 0.3, c = 0.5, ℓ = 0 (v* = (ε, 0, …, 0)):
ℓ1: optimal constant = median of v*'s entries = 0, worst case **ε = 0.3**, uniform gives 2ε(1 − 1/n) = 0.5; ℓ∞: optimal constant = midrange (r_max + r_min)/2 = ε/2 = 0.15, worst case 0.15 vs 0.25 for uniform (r_max = min(c, ε−(n−1)ℓ), r_min = max(ℓ, ε−(n−1)c)). ℓ2 and generalised KL Σ r log(r/q̂) − r + q̂: optimal constant ε/n (mean). Also non-uniqueness in U: n = 8, ε = 0.3, c = 0.07, ℓ = 0.01: v* = (0.07³, 0.05, 0.01⁴) and Σ_j|v*_j − m| = 0.22 for every m ∈ [0.01, 0.05] (solver returned 0.034959). For the distillation gradient the consistent class is the right one: the true gradient p − q has Σ_j = 0 (shift invariance), which forces Σq̂ = 1.

**A4 (losses that depend on the student p).** The symmetry group shrinks to the stabiliser of p_T, so A1 no longer applies.
* *Value error* |V(q̂) − V(q)|, V(r) = D(p‖q_I ∪ r): for any estimate e, sup_Q |e − V| ≥ max(e − V_min, V_max − e) ≥ (V_max − V_min)/2, equality iff e = midpoint. Minimax reconstructions = the level set {r ∈ Q : V(r) = midpoint} (nonempty by the IVT on the segment [r_min, r_max] of §4; `midpoint_reconstruction`). Not unique (a hypersurface) and generically does not contain u. PROVED.
* *Forward-KL gradient error*: ∇_x KL(q‖p) = p − q, so the error q̂ − q does not involve p: uniform, uniquely (A2). PROVED.
* *Reverse-KL gradient error*: **uniform is not minimax** (REFUTED by instance). `extra.py` part 1 + `extra_check.py`: K = 2, n = 4, q_I = (0.45, 0.25), ε = 0.3, c = 0.25, ℓ = 0.01, x = (2, 1, 1.5, −0.5, −1.5, 0.3). A feasible q certifies sup_Q ‖b(q, u)‖₁ ≥ 0.942442; the consistent q̂ = (0.04678, 0.02875, 0.18812, 0.03635) has sup_Q ‖b‖₁ = 0.747407 (81³ grid of Q plus SLSQP refinement from the 40 best grid points; grid value 0.747394): 20.7 % smaller. (Its forward-KL ℓ1 worst case is 0.4425 vs 0.35 for uniform — the two criteria pull apart.)

## 3. (b) Student-shaped tail = joint I-projection; caps; envelope

**Theorem B1 (PROVED).** Let f be convex on (0, ∞) (closed perspective convention 0·f(a/0) = a·f'(∞)). For every q̂ ∈ H_ε (q̂_I = q_I),
D_f(p‖q̂) = Σ_I q_i f(p_i/q_i) + Σ_T q̂_j f(p_j/q̂_j) ≥ Σ_I q_i f(p_i/q_i) + ε f(p_T/ε) = D_f^{K+1}(p‖q),
D_f(q̂‖p) = Σ_I p_i f(q_i/p_i) + Σ_T p_j f(q̂_j/p_j) ≥ Σ_I p_i f(q_i/p_i) + p_T f(ε/p_T) = D_f^{K+1}(q‖p),
with equality iff q̂_T = ε p_T/p_T (student-shaped) when f is strictly convex. Since the true q ∈ Q ⊆ H_ε, D_f^{K+1} ≤ D_f(p‖q) (data processing for the merge channel I ∪ T → I ∪ {tail}).
*Proof.* Jensen with weights q̂_j/ε: Σ_T (q̂_j/ε) f(p_j/q̂_j) ≥ f(Σ_T p_j/ε). Second line: Jensen with weights p_j/p_T. Equality in strict Jensen iff the arguments p_j/q̂_j (resp. q̂_j/p_j) are constant. ∎
This covers KL(p‖q), KL(q‖p) (f = −log), skew JSD_λ (f_λ(t) = λt log t − (λt+1−λ)log(λt+1−λ), strictly convex), Hellinger, χ² and both orientations at once: one reconstruction is the I-projection and the reverse I-projection simultaneously for every f. VERIFIED: `bc_checks.py` (6 instances, M = 12, 5 f × 2 orientations; D(ss) = D^{K+1} to 1e−12, D^{K+1} ≤ D(true)), `test_b_student_shaped_is_joint_minimiser_and_bucket` (random Dirichlet competitors).

**When the cap binds.** ε p_j/p_T > c happens whenever the student puts relatively more tail mass on a token than the teacher's K-th probability allows (or < ℓ). In all 18 realistic instances of §6 it happens, at 2–79 coordinates.

**Theorem B2 (water-filling, PROVED).** Let f be strictly convex and C¹ on (0, ∞), p_T > 0. The problem min_{r∈Q} Σ_T r_j f(p_j/r_j) has the unique solution r* = clip(λp_T, ℓ, c) with λ ∈ [0, ∞] any root of G(λ) := Σ_T clip(λp_j, ℓ, c) = ε; the same r* is the unique minimiser of Σ_T p_j f(r_j/p_j) over Q. r* does not depend on f.
*Proof.* Separable strictly convex objective (∂²/∂r² [r f(p/r)] = p²f''(p/r)/r³ > 0), so the minimiser is unique and characterised by KKT: there is ν with r_j ∈ argmin_{[ℓ,c]} h_j(r) + νr. Here h_j'(r) = ψ(p_j/r), ψ(t) = f(t) − t f'(t), ψ'(t) = −t f''(t) < 0; so h_j'(r) = Ψ(r/p_j) with Ψ(s) := ψ(1/s) strictly increasing. Interior coordinates satisfy Ψ(r_j/p_j) = −ν, i.e. r_j = λp_j with the common λ := Ψ⁻¹(−ν); r_j = c iff Ψ(c/p_j) ≤ −ν iff λp_j ≥ c; r_j = ℓ iff λp_j ≤ ℓ. Thus r_j = clip(λp_j, ℓ, c) and Σ r_j = ε fixes the clip vector (G is continuous, nondecreasing, and strictly increasing wherever a coordinate is free, so different roots give the same vector). Other orientation: h_j(r) = p_j f(r/p_j), h_j'(r) = f'(r/p_j) strictly increasing in r/p_j — same structure, same λ. If Ψ has bounded range the solution sits at bounds with λ ∈ {0, ∞}, covered by the clip. ∎
Algorithm `waterfill` (exact, O(n log n)): on each interval between consecutive breakpoints {ℓ/p_j, c/p_j} the clip pattern is "top t₁ coordinates (largest p) at c, bottom n − t₂ at ℓ, middle linear", so G is evaluated at all breakpoints by prefix sums and the final piece is solved linearly. VERIFIED: KKT certificate for 5 f × 2 orientations × 6 instances with active caps/floors (`test_b_waterfill_kkt_certificate_all_f`); cvxpy argmins agree to solver accuracy (6.5e−5 in argument, 1.7e−9 in value; `bc_checks.out`); `test_waterfill_exact` (100 random instances, n ≤ 400).
min_Q D_f(p‖q) is then a refined bucket divergence (I, the capped and floored tokens as singletons with pinned teacher masses c, ℓ, and one free bucket). It is a certified lower bound for every q ∈ Q, at least D^{K+1}. On the realistic instances it closes 0–26 % of the gap D(true) − D^{K+1} (`capbind.out`).

**Theorem B3 (envelope/Danskin, PROVED).** (i) D_f^{K+1}(p(x)‖q) = min_{q̂∈H_ε} D_f(p(x)‖q̂) with a unique minimiser q̂_ss(x), so ∇_x D_f^{K+1} = ∇_x D_f(p‖q̂)|_{q̂ = q̂_ss fixed} = p ⊙ (φ̂ − ⟨p, φ̂⟩), φ̂_j = f'(p_j/q̂_j); on T, φ̂_j = f'(p_T/ε) is constant. (ii) The same with Q and the water-filling tail (Danskin's theorem: compact constraint set independent of x, unique minimiser). So *stop-gradient through the reconstruction gives the same gradient as differentiating through it*. VERIFIED: central FD (h = 1e−6) vs formula, 6 instances × 5 f × 2 maps, max 1.74e−9 (`d_checks.out` §4, `test_d_envelope_and_danskin_gradients`).

**Proposition B4 (KL chain rule, PROVED).** With q̃ = q_T/ε, p̃ = p_T/p_T: KL(q‖p) = KL^{K+1}(q‖p) + ε KL(q̃‖p̃), and KL^{K+1}(q‖p) = (1−ε)KL(q_I/(1−ε) ‖ p_I/(1−p_T)) + kl₂(ε‖p_T). So the usual "renormalised top-K" KD loss is the bucket loss minus the Bernoulli tail-mass term, scaled by 1/(1−ε). The forward-KL value error of the student tail is exactly ε·KL(q̃‖p̃), and its gradient error is ε‖q̃ − p̃‖₁ ≤ ε√(2KL(q̃‖p̃)) = √(2ε·ΔV) (Pinsker), which ties value error to gradient error. VERIFIED: `chain_rule_check.out` (12 rows at M = 32768; identities to 5.6e−16; max ratio 0.79).

## 4. (c) Exact value range, worst vertex, minimax value estimate

**Theorem C1 (PROVED).** For every convex f and both orientations, over q ∈ Q (q_I fixed):
min = value at the water-filling tail r* (B2), max = value at the **anti-sorted vertex** v_anti: c on the k* tail coordinates with the **smallest** student probability p_j, f on the next one, ℓ on the rest (ties arbitrary). Both points are f-independent, so they serve KL(q‖p), KL(p‖q), JSD_λ for every λ, Hellinger and χ² alike.
*Proof of the max.* r ↦ Σ_T r_j f(p_j/r_j) and r ↦ Σ_T p_j f(r_j/p_j) are convex, so the max over the polytope Q is attained at a vertex, i.e. (Lemma 0) at some permutation σ of v*: value Σ_j h(p_j, v*_σ(j)). For h(p, r) = r f(p/r), ∂_p h = f'(p/r) is nonincreasing in r; for h(p, r) = p f(r/p), ∂_r h = f'(r/p) is nonincreasing in p. Both are submodular (decreasing differences), and by the Lorentz rearrangement inequality a sum of a submodular h over a matching is maximised by the antitone matching: largest r with smallest p. ∎
Example, forward KL: max_Q KL(q‖p) = Σ_I q_i log(q_i/p_i) + Σ_j v*_j log v*_j − Σ_j v*_[j] log p_T,(j) (largest v* against smallest p). Reverse KL with ℓ = 0 and k* + 1 < n: max = +∞. The value is unbounded without a floor.
VERIFIED: `bc_checks.py` (c) brute force over all |vert(Q)| ∈ {56, 168, 280} vertices, 6 instances × 5 f × 2 orientations: max over vertices equals v_anti **exactly** (relative gap 0.0), 400 interior points per case lie in [r*, v_anti], cvxpy min agrees with the water-fill value to 1.7e−9; `test_c_exact_range_vertices`.

**Corollary C2 (PROVED).** The unique minimax estimate of the value is the midpoint (V_min + V_max)/2, with worst-case error (V_max − V_min)/2. The plug-in uniform tail has worst-case error max(V_u − V_min, V_max − V_u). The student/water-filled tail sits at V_min, so its worst-case error is the full width: it is the most pessimistic point estimate, and it is a certified lower bound. v_anti gives a certified upper bound.

## 5. (d) Gradient bias with respect to the student logits

Notation: b := ∇_x D(p‖q̂) − ∇_x D(p‖q) with ∇_x D_f(p‖q) = p ⊙ (φ − ⟨p, φ⟩), φ = f'(p/q). By B3 these are also the biases of the bucket losses. W₁(q̂) := max_{r∈Q} ‖r − q̂‖₁.

**D1. Forward KL (PROVED, exact).** b = (0_I, q̂_T − q_T), independent of p.
* ℓ1 and ℓ2 (in fact every separable convex Σ g(r_j − q̂_j)): max over Q is attained at the anti-sorted vertex **with respect to q̂** (c on the smallest q̂_j). Proof: convex in r → vertex; h(a, r) = g(r − a) has ∂_a∂_r h = −g'' ≤ 0 → antitone matching. For q̂ = student tail this is the same vertex as in C1.
* ℓ∞: max_j max(r_max − q̂_j, q̂_j − r_min), r_max = min(c, ε−(n−1)ℓ), r_min = max(ℓ, ε−(n−1)c) (each attained: the remaining n−1 coordinates can absorb ε − r_max inside [ℓ, c]).
* Universal: W₁(q̂) ≤ 2(ε − nℓ) ≤ 2ε for every q̂ ∈ Q (both r − ℓ1 and q̂ − ℓ1 are nonnegative with mass ε − nℓ); attained e.g. with c ≥ ε and q̂ a vertex.
* Uniform q̂ = m1, m = ε/n: W₁ = 2 max_{1≤a≤n−1} min(a(c−m), (n−a)(m−ℓ)) ≤ 2(ε−nℓ)(1 − 1/n) (equality iff c ≥ ε − (n−1)ℓ). ℓ2 = √(‖v*‖² − nm²) ≤ √(n(c−m)(m−ℓ)) (Bhatia–Davis; equality iff f ∈ {ℓ, c}); with ℓ = 0 this is √(ε(c − ε/n)) ≤ √(εc). ℓ∞ = max(r_max − m, m − r_min).
VERIFIED: 30 random (n, ε, c, ℓ) × {uniform, water-fill, vertex} q̂, brute force over all vertices: max error 1.1e−16 (`d_checks.out` §1, `test_d_forward_kl_worst_case_exact`).

**D2. Reverse KL (PROVED).** b = p ⊙ (δ − ⟨p, δ⟩), δ_j = log(q_j/q̂_j) on T, δ_I = 0.
* *Unbounded as ℓ → 0.* Put the teacher at the floor on one tail coordinate j that carries most of the student's tail mass, q_j = ℓ, and spread ε − ℓ over the other tail coordinates. Then ‖b‖₁ = 2p_j(1−p_j)(log(q̂_j/ℓ) + O(1/n)) → ∞. VERIFIED (`d_checks.out` 2b): ‖b‖₁ = 0.127, 0.253, 0.506, 1.013, 2.026 for ℓ = (ε/n)e^{−2,−4,−8,−16,−32}, matching 2p_j(1−p_j)L to 5 digits.
* *Bounded with a floor.* With L_j := max(|log(c/q̂_j)|, |log(q̂_j/ℓ)|) ≥ |δ_j|:
  ‖b‖₁ ≤ |⟨p,δ⟩| + Σ_T p_j|δ_j| ≤ 2Σ_T p_j L_j ≤ 2p_T log(c/ℓ) (for q̂ ∈ Q), and ‖b‖₁ ≤ ½·range(δ ∪ {0}) (mean absolute deviation ≤ half range);
  ‖b‖_∞ ≤ max(max_T p_j(L_j + Σ_T p_kL_k), max_I p_i Σ_T p_kL_k).
  For a teacher softcapped at τ_q: c ≤ e^{τ_q}/Z_q and ℓ = e^{−τ_q}/Z_q, so log(c/ℓ) ≤ 2τ_q and **‖b‖₁ ≤ 4τ_q p_T**.
* *Tightness:* the family above reaches ratio 0.967 = (1 − p_j)-type against 2Σp L once log(q̂_j/ℓ) ≥ log(c/q̂_j). Random and SLSQP-optimised q ∈ Q never exceed the bound (16 cases, ratios 0.55–0.97; `d_checks.out` §2, `test_d_random_bias_below_bounds`). Realistic size (§6, τ_q = 30): bound 11.3–23.8 in ℓ1 against true-gradient ℓ1 norms of 0.23–0.92. In practice the worst-case reverse-KL bias is uncontrolled unless the softcap is strong.

**D3. Skew JSD_λ (PROVED).** φ_j = λ log(p_j/m_j), m = λp + (1−λ)q, Δφ_j = λ log(m_j/m̂_j) on T. Since min(m_j, m̂_j) ≥ λp_j and |m_j − m̂_j| = (1−λ)|q_j − q̂_j|:
|Δφ_j| ≤ λ log(1 + (1−λ)|q_j − q̂_j|/(λp_j)); centring costs a factor 2; Jensen (concave log, weights p_j/p_T) gives
**‖b‖₁ ≤ 2λ p_T log(1 + (1−λ)W₁(q̂)/(λp_T)) ≤ 2(1−λ)W₁(q̂) ≤ 4(1−λ)(ε − nℓ).**
No floor is needed. ℓ∞: |b_j| ≤ (1−λ)(max_Q|q_j − q̂_j| + p_j W₁).
*Asymptotic tightness (PROVED for the family, VERIFIED):* teacher tail mass ε on one coordinate, uniform student tail p_k = p_T/n, uniform q̂: ‖b‖₁ = 2λp_T(1 − 1/n)log(1 + (1−λ)ε/(λp_T))(1 + o(1)), so the ratio to the bound tends to (1 − 1/n) as p_T → 0 (logarithmically slowly). Observed ratios 0.44, 0.67, 0.80, 0.89 at p_T = 0.31, 5.7e−2, 8.1e−3, 1.5e−4 (n = 36; `d_checks.out` 3b).

## 6. Is there a simultaneously optimal reconstruction? Realistic trade-off

**T1 (PROVED).** For forward KL with consistent reconstructions, the gradient-minimax set is {u} (A2, any of ℓ1/ℓ2/ℓ∞) and the value-minimax set is {r : V(r) = midpoint} (A4). A simultaneously minimax reconstruction exists iff V(u) = (V_min + V_max)/2. Generically false. In all 18 realistic instances below |V(u) − midpoint| ∈ [0.69, 3.32] nats (forward KL). Value and gradient are separate decisions, though (one is logged, the other trains), so the pair (midpoint value, uniform gradient) is jointly minimax. The student tail is optimal for a third criterion: it is the f-uniform certified lower bound, and its gradient is the exact gradient of that bound (B3).

**T2 (VERIFIED, `realistic.py` → `realistic.out`, seed 20261203, 1.9 s).** M = 32768. Teachers: Zipf s = 1.1 (no softcap known → ℓ = 0); LLM-like u ~ 2.5·N(0,1) with 20 spikes +8, softcapped at τ_q = 30 and τ_q = 10 (ℓ = e^{−τ_q}/Z_q). Student = teacher pre-activation + σ·N(0,1), σ ∈ {0.5, 1.5}, same softcap. "ss" = water-filled student tail (= the bucket loss whenever the cap does not bind). Excerpt at K = 64 (all K ∈ {32, 64, 128} are in the file and show the same pattern):

| teacher, σ | ε | k* | fwd-KL value abs err: unif / ss / mid | worst-case value err: unif / ss / mid | fwd-KL grad ℓ1 actual: unif / ss | fwd-KL grad ℓ1 worst (exact): unif / ss | rev-KL grad ℓ1: unif / ss | JSD grad ℓ1: unif / ss |
|---|---|---|---|---|---|---|---|---|
| Zipf, 0.5 | 0.434 | 296 | 0.465 / 0.056 / 1.679 | 2.95 / 3.47 / 1.74 | 0.529 / 0.172 | 0.8595 / 0.8670 | 1.25 / 0.206 | 0.136 / 0.045 |
| Zipf, 1.5 | 0.434 | 296 | 0.461 / 0.459 / 1.999 | 4.00 / 4.92 / 2.46 | 0.529 / 0.447 | 0.8595 / 0.8673 | 1.07 / 0.704 | 0.095 / 0.109 |
| cap30, 0.5 | 0.210 | 314 | 0.565 / 0.024 / 1.464 | 2.39 / 2.98 / 1.49 | 0.308 / 0.077 | 0.4155 / 0.4196 | 0.782 / 0.095 | 0.083 / 0.021 |
| cap30, 1.5 | 0.210 | 314 | 0.562 / 0.204 / 1.470 | 2.58 / 3.35 / 1.67 | 0.308 / 0.204 | 0.4155 / 0.4196 | 0.979 / 0.495 | 0.064 / 0.060 |
| cap10, 0.5 | 0.814 | 635 | 1.905 / 0.067 / 4.723 | 7.61 / 9.58 / 4.79 | 1.140 / 0.259 | 1.596 / 1.628 | 1.28 / 0.275 | 0.173 / 0.065 |
| cap10, 1.5 | 0.814 | 635 | 1.862 / 0.540 / 4.718 | 8.11 / 10.52 / 5.26 | 1.140 / 0.676 | 1.596 / 1.628 | 1.30 / 0.794 | 0.165 / 0.145 |

Findings: (1) Q is huge (k* = 159–874 tokens can sit at the cap), so worst-case criteria are very pessimistic. The forward-KL value range is [0.03, 4.5] nats for a true value of 0.10. (2) Uniform's minimax advantage in worst-case forward-KL gradient ℓ1 is 0.48–2.75 % over all 18 instances (0.3–2.8 % in ℓ∞). The student tail reduces the actual forward-KL gradient ℓ1 error by 1.13–4.50×. It reduces the reverse-KL one by 1.36–8.31× and the JSD one by 0.83–4.0× (JSD is mixed at σ = 1.5). It reduces the forward-KL value error by 0.88–29.6×, reverse-KL 2.3–22×, JSD 0.73–17×. (3) The midpoint estimate, minimax for value, has 3.9–76× the actual forward-KL value error of the student tail, because the truth sits near V_min. (4) A naive student is the regime where ss can lose: here the student is a perturbed teacher; an anti-correlated tail would reverse the ranking. Recommendation: train on the bucket loss (water-filled when the cap binds). If guarantees are needed, report the certified interval [D(p‖r*), D(p‖v_anti)].
**X (CONJECTURED/observational, `extra.out` part 2).** Tempered tail clip(λp^β, ℓ, c) with β = least-squares slope of log q_I on log p_I: against β = 1 (student tail) the forward-KL value error falls in 6 of 6 settings (K = 64): 0.042→0.024, 0.341→0.123, 0.066→0.007, 0.561→0.526, 0.054→0.023, 0.444→0.025. The forward-KL gradient ℓ1 error rises in 6 of 6 (e.g. 0.135→0.141, 0.257→0.343), and JSD is mixed. Value and gradient pull apart here too. The slope is range-restricted on the top-K (errors-in-variables attenuation, β = 0.27–0.35 at σ = 1.5). No theorem.

## 7. (e) Streaming (K+1)-bucket monoids

Model: the oracle message (I, q_I, ε) — ε sent directly (§8) — is known before the student's pass. Softcapped student logits make plain exp-sums safe (as in D1).

**Theorem E1 (PROVED).** Index-dependent additive statistic T(j, x_j) = e^{x_j}·[j ∉ I]·e₀ + x_j·[j ∈ I]·e_{slot(j)} ∈ R^{1+K}. Σ_j T = (Z_T, x_I) with Z_T := Σ_{j∉I} e^{x_j} accumulated **directly**. (R^{1+K}, +, 0) is a commutative monoid; each I-slot receives exactly one nonzero contribution, so any sharding of the coordinate axis (ragged, I anywhere) merges by one all-reduce of K+1 scalars per row. With Z = Z_T + Σ_I e^{x_i}, P_b = (e^{x_I}, Z_T)/Z, Q_b = (q_I, ε), φ_b = f'(P_b/Q_b), φ̄ = Σ_b P_bφ_b:
D_f^{K+1} = Σ_b Q_b f(P_b/Q_b); x̄_i = P_i(φ_i − φ̄) (i ∈ I); x̄_j = g₀e^{x_j} with g₀ = (φ_T − φ̄)/Z (j ∉ I).
*Proof.* P = softmax of the bucket logits ξ = (x_I, log Z_T); ∂D/∂P_b = φ_b; softmax chain rule ∂D/∂ξ_b = P_b(φ_b − φ̄); ∂ξ_T/∂x_j = e^{x_j}/Z_T and P_T/Z_T = 1/Z. ∎
Broadcast: g₀ plus the K point values x̄_I = **K+1 numbers** (K+2 if Z is shipped separately instead of being folded into g₀). After the forward all-reduce every shard holds (Z_T, x_I) and computes g₀, x̄_I itself, so the backward needs **no communication** (one more local pass: 1 exp + 1 mul per coordinate). By B3 these cotangents equal the stop-gradient student-tail cotangents p ⊙ (φ̂ − ⟨p, φ̂⟩).
O(1) special cases (PROVED, same proof): forward KL^{K+1}(q‖p) = C − A + log Z − ε log Z_T, A = Σ_I q_i x_i; reverse KL^{K+1}(p‖q) = B/Z + (Z_T/Z)(log Z_T − log ε) − log Z, B = Σ_I e^{x_i}(x_i − log q_i); α-family: φ(Z^{−α}[Σ_I q_i^{1−α}e^{αx_i} + ε^{1−α}Z_T^α]). State: 3 numbers. Cotangents: forward x̄_i = e^{x_i}/Z − q_i, x̄_j = e^{x_j}(1/Z − ε/Z_T), from 2 broadcast scalars; reverse from 3 (log Z, L, g_T = (log(Z_T/(Zε)) − L)/Z). Uniform tail (q̂ fixed in advance): KL(q̂‖p) = Σq̂ log q̂ − W + log Z with W = Σ_j q̂_j x_j; KL(p‖q̂) = B'/Z − log Z with B' = Σ_j e^{x_j}(x_j − log q̂_j): 2 numbers.
VERIFIED (`e_checks.out`, `test_e_*`): M = 600, K = 32, three ragged shards, block 77, random merge order. Values vs dense to 4.2e−16 relative; x̄ vs complex-step (h = 1e−30) to 8.9e−16 for JSD, KL both ways, Hellinger, χ²; Σx̄ = 0 to 1e−13. 3-number and 2-number monoids: value 1.1e−14, cotangent 5.4e−16.

**Theorem E2 (minimal dimensions; D1 §4 Lemma 1 applied).** For a block B ⊇ I containing ≥ 1 tail coordinate, the remaining coordinates (tail only) enter only through z = Σ_rest e^{x_j}, which ranges over an open interval. By Lemma 1 any differentiable summary of B has dimension ≥ dim span{∇_B L(B, z) : z}.
(i) **JSD_λ: ≥ K+1 (PROVED for generic x_I: e^{x_i}/q_i pairwise distinct).** ∇_B L = Σ_{i∈I} a_i(z)e_i + g₀(z)(e^{x_j})_{j∈B∩T}, so the span has full dimension K+1 iff a_1..a_K, g₀ are linearly independent functions of s = Z_B + z. Continue analytically: s·a_i contains −λe^{x_i}log(λe^{x_i} + (1−λ)q_i s), which has a logarithmic branch point at s_i = −λe^{x_i}/((1−λ)q_i) < 0. The only other occurrence of that logarithm is inside φ̄ (term P_iφ_i), and φ_T's branch points (0, Z_I, λZ_I/(λ+(1−λ)ε)) are ≥ 0. If Σc_ia_i + c₀g₀ ≡ 0, the monodromy around s_i gives 2πiλ(e^{x_i}/s)[−c_i + (Σ_k c_ke^{x_k} + c₀)/s] ≡ 0, hence c_i = 0 for every i and then c₀ = 0. ∎ So (Z_T, x_I) is minimal and a streaming state carries |I ∩ prefix| + 1 numbers.
(ii) **Bucket KL (both directions) and α-family: exactly 3.** The gradient lies in span{(−q_I, 0), e^{x_B}, (0, e^{x_{B∩T}})} (forward; analogous for reverse), and the coefficients 1, 1/Z, ε/Z_T are independent functions of z because Z − Z_T = Z_I > 0.
(iii) **Uniform-tail KL: exactly 2** (span{q̂_B, e^{x_B}}).
VERIFIED at 50 digits (`e_checks.out`, K = 4): numerical rank 5 = K+1 for JSD (σ₅/σ₁ = 3.5e−10, next 2.4e−52), 3 for KL both ways (next 1.9e−51).

**Theorem E3 (uniform-tail JSD is not one-pass streamable, PROVED).** For a block of n_b tail coordinates, x̄_je^{−x_j} = (λ/Z)(h(x_j − s) − φ̄), h(d) = −log(λ + (1−λ)(ε/n)e^{−d}), s = log Z. Differences remove φ̄. As functions of w = e^s, the h(x_j − s) = −log(λ + β_jw) with distinct β_j = (1−λ)(ε/n)e^{−x_j} have distinct branch points, so they are independent modulo constants. Since s ranges over an interval (move any non-block coordinate), Lemma 1 gives dimension ≥ n_b − 1, uniformly unbounded in n. This is D1 Thm 4's argument. VERIFIED: rank n_b at 50 digits for n_b = 4, 6, 8. Two passes suffice (Z first; D1 Thm 5). **Structural consequence:** the student-shaped choice is what makes every f-divergence, JSD included, exactly one-pass with K+1 numbers.

**Complexity and crossover (PROVED counts).** Per row: forward M exp + M add (identical to the log-sum-exp the student softmax needs anyway) + K gathers + O(K) loss; backward M exp + M mul + K writes; workspace K+1 scalars (3 for KL), never a row of logits. Wire per row and shard: forward all-reduce K+1 scalars (KL: 3), backward 0.

| N rows | N(K+1) wire scalars, K = 32 / 64 / 128 | KL: 3N | materialised logits N·M (M = 32768) |
|---|---|---|---|
| 1024 | 33,792 / 66,560 / 132,096 | 3,072 | 3.36e7 |
| 2048 | 67,584 / 133,120 / 264,192 | 6,144 | 6.71e7 |
| 4096 | 135,168 / 266,240 / 528,384 | 12,288 | 1.34e8 |
| 8192 | 270,336 / 532,480 / 1,056,768 | 24,576 | 2.68e8 |
| 16384 | 540,672 / 1,064,960 / 2,113,536 | 49,152 | 5.37e8 |
| 32768 | 1,081,344 / 2,129,920 / 4,227,072 | 98,304 | 1.07e9 |

Crossover guard: the conventional top-K KD loss (renormalised teacher) needs the same pass, log Z (1 all-reduced scalar) and the K gathered logits, i.e. the same K+1 numbers. The bucket loss replaces log Z by Z_T (Z = Z_T + Σe^{x_I}), so it costs nothing extra at every N including 1024. By B4 it equals (1−ε)·(renormalised KD) + kl₂(ε‖p_T).

## 8. (f) Precision note (bonus; VERIFIED, `extra.out` part 3, M = 32768, K = 64)
Relative error of ε, by cancellation 1 − Σq_I vs directly from log-tail sums:

| ε | binary32 cancel | binary32 direct | (1,8,7) q_I, fp32 sum, cancel | log ε sent in (1,8,7) |
|---|---|---|---|---|
| 1e−1 | 3.6e−7 | 5.1e−7 | 3.1e−3 | 5.9e−3 |
| 1e−3 | 4.7e−5 | 2.8e−7 | 2.3e−2 | 5.5e−4 |
| 1e−4 | 1.7e−4 | 9.8e−8 | **1.14** | 2.5e−2 |
| 1e−6 | 1.3e−2 | 1.2e−7 | **3.3e2** | 5.8e−3 |

Model: |ε̂ − ε| ≲ (u_op + γ_K)(1 − ε), relative ≈ (u_op + γ_K)/ε. Direct: relative ≲ u(|log Z_T| + |log Z|) + u, independent of ε; bf16 log ε: ≤ |log ε|·2⁻⁸. Fix, as in the brief: the student accumulates Z_T directly over T (what E1's monoid does), and the oracle sends log ε (or log Z_tail^q) in binary32.

## 9. Code (for porting into `verify/`)
`/workspace/claude-work/scratch/coord1/theo-d2/d2_tail.py`. Every function has a docstring. Tail vectors are ordered as `tail_index(M, I)`.
* geometry: `check_feasible`, `greedy_vertex_params(n, eps, c, ell) -> (k*, f)`, `greedy_vertex`, `anti_sorted_vertex(w, eps, c, ell)`, `waterfill(w, eps, c, ell) -> (r, lam)` (exact), `uniform_tail`, `student_tail`, `full(q_I, r, I, M)`, `make_oracle(y, K)` (ε computed directly).
* divergences: `fdiv(P, Q, name, lam)` for `kl_pq`, `kl_qp`, `jsd`, `hel`, `chi2`; `f_of_t`, `fprime`; `grad_x(P, Q, name, lam)` (w.r.t. student logits); `bucket_div`.
* (c): `value_range(...) -> {min, max, mid, half_width, r_min, r_max}`, `midpoint_reconstruction`.
* (d): `fwdkl_grad_worst(rhat, eps, c, ell) -> {l1, l2, linf, r_l1l2}` (exact), `fwdkl_uniform_l1_closed_form`, `revkl_grad_bias_bound`, `jsd_grad_bias_bound`.
* (e): `BucketMonoid` (generic f: `from_block`, `merge`, `loss_and_broadcast -> (L, g0, xbar_I)`, `cotangent_block`), `KLBucketMonoid` (3 numbers, both directions), `UniformKLMonoid` (2 numbers).
Scripts and outputs (all `OMP_NUM_THREADS=1`, fixed seeds in the files): `test_d2_tail.py` (37 tests, 1.5 s); `a_minimax.py` (42 s), `bc_checks.py` (1 s), `d_checks.py` (3 s), `e_checks.py` (0.4 s), `realistic.py` (2 s), `extra.py` (6 s), `extra_check.py`, `chain_rule_check.py`, `capbind.py`, each with a `.out` file. Not yet done for the gate: a (1,8,7)-operand run of the monoid. Only the ε/p_T cancellation was measured.

## 10. Suggested kills and follow-ups
Kills: **K-D2-1** "uniform minimax for every permutation-invariant convex loss" without Σq̂ = ε (ℓ1: median; ℓ∞: midrange; §2 A3). **K-D2-2** "uniform minimax when the loss depends on p" (reverse-KL gradient instance, §2 A4). **K-D2-3** "reverse-KL bias bounded by O(ε)": unbounded as ℓ → 0 (§5 D2). **K-D2-4** "uniform-tail JSD one-pass" (E3).
Follow-ups:
* **D2-F1** Bayes and minimax-regret reconstruction under an exchangeable-given-p prior on teacher tails. Is the tempered water-fill clip(λp^β) Bayes-optimal for gradient MSE, and what is the right β estimator (errors-in-variables)?
* **D2-F2** Minimax reconstruction for p-dependent gradient losses (reverse KL, JSD) as a weighted Chebyshev centre in log-space. Algorithm and gain over uniform (20.7 % at n = 4).
* **D2-F3** Teacher-side side information: which O(1) extra tail statistics (tail entropy, a few tail quantiles, Σ_T q_j²) shrink the certified interval [D(p‖r*), D(p‖v_anti)] the most per transmitted scalar?
* **D2-F4** (1,8,7)/binary32 error bounds for the (K+1)-bucket monoid (bucket JSD summands in non-negative form, as in D1 Thm 5(a)).

## 11. Practical: computing the water-filling λ in a streaming setting (P1, P2)

G(λ) = Σ_T clip(λp_j, ℓ, c) is continuous, nondecreasing and piecewise linear. In the clipped tail q̂ = clip(λp_T, ℓ, c), the capped coordinates are the **largest** tail p_j and the floored ones the smallest.
Four options, measured on the 405 production records of §13 (`prod_tables.out` Table A). p_j is from the student and ε, c, ℓ come from the oracle.

| method | extra passes over the tail | measured |
|---|---|---|
| sort the tail, sweep breakpoints (`waterfill`) | 0 (but O(n log n) per row) | 31–51 ms per row in numpy (n ≈ 131k–262k) |
| bisection in log λ to rel. 2⁻²⁴ (`lam_bisect`) | 28–29, one reduction each | 28–29 |
| safeguarded Newton on the clip pattern (`lam_newton`) | 0 if ε·p_max/p_T ≤ c and ε·p_min/p_T ≥ ℓ (p_max, p_min tracked in the forward), else 2–4; each pass = one reduction of 3 scalars (count, mass above c/λ, below ℓ/λ) | mean 1.04–2.07, max 4 |
| **top-m candidates** (`lam_from_candidates`, `ClippedTailMonoid`) | **0**: forward keeps the m largest tail logits (+ the min tail logit); λ solved in O(m log m) after the merge | m = 128: certified 405/405; m = 32: 63–100 % per cell; max #capped = 114 |

*Newton, why it is safe (≤ 5 lines, PROVED):* without a binding floor, G is concave (min(λp_j, c) is concave). Start at λ₀ = ε/p_T with G(λ₀) ≤ ε. The linearisation g_k of the current clip pattern satisfies g_k ≥ G, so λ_{k+1} = g_k⁻¹(ε) ≤ λ*. Then G(λ_{k+1}) ≤ ε, λ increases monotonically, the capped set grows strictly, and the iteration stops (exactly) when the pattern repeats: at most #capped + 1 steps. A floor that binds breaks concavity; `lam_newton` then keeps a bracket and bisects if a step leaves it. In all 405 records the floor never bound (#floored = 0, including softcap τ = 10).
*Certificate for the candidate solve (PROVED):* solve Σ_{cand} clip(λp_j, ℓ, c) + λR = ε, where R = p_T − Σ_{cand} p_j treats the non-candidates as unclipped. If λ·min(top-m) ≤ c and λ·p_min ≥ ℓ, the non-candidates really are unclipped, so λ is the exact water-filling root. Otherwise fall back to Newton.
**Clipped-tail monoid (`ClippedTailMonoid`, VERIFIED).** State per row: Z_T (direct), x_I, top-m tail logits with indices, minimum tail logit (bottom-m only if the floor can bind). Merge = sum / slot union / top-m of union.
* Finalize: λ; value D_f(p‖q_I ∪ q̂) = Σ_I q_i f(P_i/q_i) + Σ_cand q̂_j f(p_j/q̂_j) + R·λf(1/λ). On the free coordinates q̂ = λp, so their f-terms collapse to one closed form.
* Danskin gradient (§3 B3): φ̄ = Σ_I P_iφ_i + Σ_cand p_jφ_j + R·f'(1/λ). Backward: x̄_j = p_j(f'(p_j/clip(λp_j, ℓ, c)) − φ̄) with broadcast (log Z, λ, c, ℓ, φ̄).
* No extra pass and no backward communication.
* Tests: `test_clipped_tail_monoid_exact` (4 f, cap binding, M = 4000, 7 ragged blocks): value 1e−13, gradient 1e−14 vs dense; `test_lam_solvers_agree_with_sort` (150 random instances).
* Wire per row and shard: K + 2 all-reduced scalars plus a top-m merge (P·m logits all-gathered, or a tree merge). K = 64, m = 128: 194 numbers per row, i.e. 198,656 (N = 1024) … 6,356,992 (N = 32768) per shard.

## 12. Gradient bias of KL(p‖q) and JSD with explicit softcap constants (P3)

Bias b := ∇_x D(p‖q̂) − ∇_x D(p‖q) (§5). Exact identity for a teacher softcapped at τ_q with K-th largest logit y_(K): **log(c/ℓ) = y_(K) + τ_q** (c = e^{y_(K)}/Z_q, ℓ = e^{−τ_q}/Z_q), so log(c/ℓ) < 2τ_q.

| loss | clipped tail (in Q) | uniform tail (in Q) | unclipped student tail |
|---|---|---|---|
| KL(q‖p), ℓ1 | ≤ 2(ε − nℓ) | exact: 2 max_a min(a(c−m), (n−a)(m−ℓ)) ≤ 2(ε−nℓ)(1−1/n) | ≤ 2ε |
| KL(p‖q), ℓ1 | ≤ 2Σ_T p_jL_j ≤ **2p_T(y_(K) + τ_q) ≤ 4τ_q p_T** | same | ≤ 2p_T·max(log Z_T^q + τ_q, log(nc/ε) + 2τ_p) |
| KL(p‖q), ℓ∞ | ≤ max_j p_j(L_j + Σ_T p_kL_k) | same | same with its L_j |
| JSD_λ, ℓ1 | ≤ 2λp_T log(1 + 2(1−λ)(ε−nℓ)/(λp_T)) | same | same with ε − nℓ → ε |

Here L_j = max(|log(c/q̂_j)|, |log(q̂_j/ℓ)|), and for the unclipped tail log(ε/ℓ) = log Z_T^q + τ_q. The low side uses q̂_j ≥ ε e^{−2τ_p}/n for a student softcapped at τ_p.
**REFUTED: the c/ℓ form for the unclipped student tail** (`bound_cex.py`, `test_revkl_bound_needs_clipping`). K = 32, M = 2000, ε = 0.8, ℓ = 1e−8 (τ_q = 18.42), teacher at its floor on the tail token that carries the student's tail mass 0.05. Results:

| tail | ‖b‖₁ | vs 2p_T log(c/ℓ) = 1.335 |
|---|---|---|
| unclipped (q̂_{j0} = 0.8 ≫ c = 0.00625) | **1.729** | exceeds it |
| clipped | 1.268 | below |
| uniform | 1.008 | below |

The corrected bound 2p_T(log Z_T^q + τ_q) = 1.820 holds for the unclipped tail. Clipping is what makes the τ_q-bound valid.
**Measured at production shapes** (K = 64, mean over M ∈ {131072, 202048, 262144}, 3 students, 3 rows; `prod_tables.out` Table D):

| teacher | p_T | ε | rev-KL ‖b‖₁ clip / ss / unif | bound 2p_T(y_(K)+τ_q) | JSD ‖b‖₁ clip / ss / unif | JSD bound |
|---|---|---|---|---|---|---|
| llm_low | 0.047 | 0.014 | 0.041 / 0.042 / 0.158 | 3.61 | 0.0030 / 0.0030 / 0.0064 | 0.019 |
| llm_mid | 0.144 | 0.066 | 0.138 / 0.146 / 0.763 | 11.54 | 0.0140 / 0.0146 / 0.0335 | 0.089 |
| llm_high | 0.576 | 0.459 | 0.451 / 0.482 / 2.121 | 45.57 | 0.0735 / 0.0771 / 0.1605 | 0.546 |
| zipf (ℓ = 0) | 0.606 | 0.476 | 0.481 / 0.528 / 1.838 | ∞ | 0.0788 / 0.0829 / 0.1581 | 0.565 |
| s10_mid (τ_q = 10) | 0.863 | 0.831 | 0.483 / 0.483 / 1.663 | 30.82 | 0.0954 / 0.0954 / 0.2012 | 0.926 |

The worst-case bounds are 64–101× above the typical reverse-KL bias and 6–10× above the typical JSD bias. Uniform has 3.4–5.5× the reverse-KL bias of the clipped tail and 2.0–2.4× its JSD bias.

## 13. Recommendation at production shapes (P4, P5)

Study (`prod_study.py`; `prod_<M>.json`, `prod_tables.out`, `rec_table.out`, `rule_check.out`; 18–37 s per M):
* Shapes: M ∈ {131072, 202048, 262144}, K ∈ {32, 64, 128}, 3 rows per configuration, seeds from crc32 of the configuration name.
* Teachers: llm_low / llm_mid / llm_high (Gaussian bulk sd 2 plus a 2000-token Zipf head with s = 3 / 2 / 1.2, softcap 30; entropy ≈ 1.7 / 2.9 / 6.6 nats; ε@64 ≈ 0.014 / 0.066 / 0.46); zipf (s = 1.1, no softcap, ℓ = 0); s10_mid (llm_mid with softcap 10, ε ≈ 0.84).
* Students: iid0.5 and iid1.5 (iid noise on teacher pre-activations, "well-trained" vs "early"); temp0.8 (0.8 × teacher pre-activation + N(0, 0.3²), a temperature mismatch).
* Tails compared: clip (water-filled student), ss (unclipped), unif, mix = (clip + unif)/2, renorm (renormalised top-K KD, tail gradient 0).
* Metric: gradient relative ℓ2 error vs the true teacher (best per row in bold). The value column is (estimate − true)/true.

| teacher (ε@64) | student | fwd-KL grad rel ℓ2: clip / mix / unif / renorm | rev-KL grad rel ℓ2: clip / mix / unif | JSD grad rel ℓ2: clip / mix / unif | fwd-KL value rel err: clip / head-transfer / unif |
|---|---|---|---|---|---|
| llm_low (0.014) | iid0.5 | **0.001** / 0.002 / 0.003 / 0.027 | **0.022** / 0.042 / 0.360 | **0.010** / 0.033 / 0.111 | -0.078 / -0.066 / +1.320 |
| llm_low (0.014) | iid1.5 | 0.001 / **0.001** / 0.001 / 0.055 | 0.089 / **0.049** / 0.179 | 0.025 / **0.004** / 0.031 | -0.052 / -0.040 / +0.102 |
| llm_low (0.014) | temp0.8 | **0.001** / 0.001 / 0.002 / 0.393 | **0.039** / 0.041 / 0.391 | **0.002** / 0.006 / 0.021 | -0.017 / -0.012 / +0.168 |
| llm_mid (0.067) | iid0.5 | **0.010** / 0.014 / 0.025 / 0.073 | **0.029** / 0.085 / 0.942 | **0.016** / 0.066 / 0.200 | -0.128 / -0.069 / +3.295 |
| llm_mid (0.065) | iid1.5 | 0.014 / **0.012** / 0.015 / 0.152 | 0.183 / **0.077** / 0.796 | 0.075 / **0.016** / 0.133 | -0.128 / -0.077 / +0.392 |
| llm_mid (0.065) | temp0.8 | **0.011** / 0.016 / 0.021 / 0.584 | 0.090 / **0.062** / 0.921 | **0.018** / 0.033 / 0.094 | -0.080 / -0.064 / +0.638 |
| llm_high (0.467) | iid0.5 | **0.100** / 0.137 / 0.244 / 0.810 | **0.182** / 0.463 / 4.412 | **0.125** / 0.375 / 1.104 | -0.514 / -0.134 / +13.812 |
| llm_high (0.448) | iid1.5 | 0.097 / **0.078** / 0.097 / 1.004 | 0.502 / **0.261** / 1.879 | 0.260 / **0.088** / 0.411 | -0.517 / -0.191 / +1.594 |
| llm_high (0.460) | temp0.8 | **0.074** / 0.115 / 0.162 / 0.707 | **0.162** / 0.215 / 1.739 | **0.096** / 0.162 / 0.365 | -0.323 / -0.237 / +3.567 |
| zipf (0.477) | iid0.5 | **0.086** / 0.111 / 0.195 / 0.832 | **0.192** / 0.290 / 3.588 | **0.124** / 0.225 / 0.867 | -0.523 / -0.128 / +6.071 |
| zipf (0.477) | iid1.5 | 0.069 / **0.053** / 0.064 / 0.944 | 0.447 / **0.276** / 1.283 | 0.277 / **0.108** / 0.262 | -0.459 / -0.064 / +0.605 |
| zipf (0.477) | temp0.8 | **0.047** / 0.066 / 0.087 / 0.632 | **0.131** / 0.151 / 0.832 | **0.074** / 0.106 / 0.167 | -0.226 / -0.108 / +0.819 |
| s10_mid (0.838) | iid0.5 | **0.736** / 1.538 / 2.861 / 3.167 | **0.747** / 1.634 / 11.461 | **0.724** / 1.507 / 3.614 | -0.973 / -0.872 / +25.780 |
| s10_mid (0.836) | iid1.5 | **0.614** / 0.642 / 0.878 / 3.190 | 0.756 / **0.660** / 2.191 | 0.606 / **0.579** / 0.871 | -0.941 / -0.828 / +2.819 |
| s10_mid (0.837) | temp0.8 | **0.681** / 1.377 / 2.145 / 4.455 | **0.698** / 1.445 / 7.615 | **0.673** / 1.361 / 2.666 | -0.933 / -0.747 / +16.627 |

All K ∈ {32, 64, 128} and all M show the same pattern. The M-spread of clip rel ℓ2 at K = 64 is ≤ 0.03 except s10_mid (0.70–0.76).

**Training gradients (VERIFIED on 405 records; synthetic families, so the thresholds are tuned to them).**
* **Default: clipped student tail.**
  * Rel ℓ2 regret vs the per-cell best over 45 cells (5 teachers × 3 students × 3 K): fwd KL mean 1.07 (max 1.42), rev KL 1.29 (2.40), JSD 1.85 (7.65; the max is in a cell whose absolute error is 0.025).
  * Clipped vs unclipped student tail: clipping never loses more than 0.5 % in rel ℓ2 (min ratio 0.9946) and wins by median 1.05/1.01/1.01 and up to 6.4/3.9/2.8× (fwd/rev/JSD). Use it, especially with heavy-tailed teachers.
* **Noisy or early student → mix.** When the student is far from the teacher (iid1.5 cells), mix = (clip + uniform)/2 wins.
  * Rule: use mix if the computable head-conditional KL(q_I/(1−ε) ‖ p_I/(1−p_T)) > 0.2 nats, else clip.
  * Mean per-record ratio to the best tail: 1.006 (fwd KL), 1.07 (rev KL), 1.12 (JSD), against 1.07 / 1.30 / 1.99 for always-clip.
  * Median head-KL: 0.009–0.10 for iid0.5 and temp0.8 students, 0.075–0.95 for iid1.5.
* **Never uniform** (fwd/rev/JSD regret mean 2.1 / 12.7 / 6.3×, max 4.4 / 39 / 13). **Never renormalised top-K**: it is never best; its rel ℓ2 is 0.03–4.8. With strong softcap and a noisy student (s10_mid, iid1.5) its cosine with the true gradient falls to 0.33 / 0.03 / 0.17 (fwd / rev / JSD).
* Cost: clip costs zero extra passes (§11). Mix is free for KL(q‖p), since x̄_j = p_j − q̂_j is computed in the backward pass. For KL(p‖q) and JSD, mix's φ̄ = Σ_T p_j f'(p_j/q̂_j) is not closed-form: it needs one extra reduction pass, or the deferred-linear accumulation of D1 §3.

**Reporting the loss value (VERIFIED).**
* Certified lower bound: the clipped-tail value. It is ≥ the bucket value and always ≤ the truth (§3 B2). Measured −1.4 % … −18 % for llm_low/mid and −17 % … −99 % for heavy tails and strong softcap, over all K.
* Best point estimate for KL (both directions): **head-transfer** V̂ = KL^{K+1} + ε·KL(q̃_I‖p̃_I) (forward) and V̂ = KL^{K+1}(p‖q) + p_T·KL(p̃_I‖q̃_I) (reverse).
  * It uses the exact chain rule of §3 B4 and replaces the unobservable tail-conditional KL by the head-conditional one.
  * Mean |rel err| over 45 cells: 0.245 forward, 0.281 reverse. Clip: 0.394 / 0.444. Uniform: 5.2 / 6.4.
  * It is a heuristic that assumes tail errors resemble head errors. It is still biased low under strong softcap (−0.75 … −0.87 on s10_mid).
* JSD (no chain rule): report the clipped lower bound (mean |rel| 0.41).
* Upper bound: the anti-sorted vertex. The certified interval is 0.7–187× the true value wide (forward KL; JSD 0.2–38×) and +∞ for reverse KL without a floor. It is useful only as a worst-case flag.
* **Never** report the uniform plug-in (mean |rel| 3.7–6.4, max 30), the midpoint (worse), or the renormalised top-K value (−6 % … −92 %, all K).

## 14. Practical summary per option (cost per row; N rows; P vocabulary shards)

| tail | statistics (one forward pass) | extra passes | value | gradient quality (§13) |
|---|---|---|---|---|
| bucket / unclipped student | Z_T, x_I (K+1) | 0 | = D^{K+1} (lower bound) | good; clip is never worse |
| **clipped student** | Z_T, x_I, top-m (m = 128), min | 0 (certified 405/405), else ≤ 4 Newton reductions | certified lower bound | **best default** |
| mix (clip + uniform)/2 | as clip (+ Σ_T x_j for its KL(q‖p) value) | 0 for KL(q‖p); +1 for KL(p‖q), JSD | — | best for noisy or early students |
| uniform | KL: 2 numbers; JSD: none finite | 0 (KL), +1 (JSD, Thm E3) | badly biased (+9 % … +2830 %) | worst except renorm |

## 15. Cross-check of the coordinator's verified items
`verify/test_thm_d2_topk_tail_reconstruction.py` passes here (34 passed, 4.5 s). These coordinator results agree with mine: coarse identity, DPI, clip minimiser, uniform minimax, anti-sorted vertex, ℓ1 ≤ 2(ε−nℓ), uniform ℓ2 worst case = √(‖v*‖² − ε²/n). Two corrections:
1. **ℓ∞ for the uniform tail.** max(c − ε/n, ε/n − ℓ) is exact only if c ≤ ε − (n−1)ℓ and ℓ ≥ ε − (n−1)c. In general the exact value is max(min(c, ε−(n−1)ℓ) − ε/n, ε/n − max(ℓ, ε−(n−1)c)). Example n = 4, ε = 0.3, c = 0.5, ℓ = 0: 0.225, not 0.425 (`test_uniform_linf_worst_case_general_formula`). c > ε does occur with peaked teachers and small ε.
2. **THM-D2 §5 line "student-shaped tail ≤ 2p_T log(c/ℓ) ≤ 4τ_q p_T"** holds for the clipped tail, not the unclipped one (§12 instance: 1.729 > 1.335).

Minor: the coordinator's reference `waterfill` (200 bisection steps, then a global rescale) is fine as a test oracle. Production should use §11 (top-m, or Newton with ≤ 4 reductions).
New files for this wave (all in `scratch/coord1/theo-d2/`): `d2_practical.py` (lam_newton, lam_bisect, lam_from_candidates, ClippedTailMonoid, explicit bounds), `prod_study.py`, `prod_tables.py`, `rec_table.py`, `rule_check.py`, `bound_cex.py`, each with `.out`/`.json`; `test_d2_tail.py` now has 44 tests (2.1 s).
