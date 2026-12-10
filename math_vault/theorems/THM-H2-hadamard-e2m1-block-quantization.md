# THM-H2 — Randomized Hadamard Rotation + Block-E2M1 Quantization: Exact Worst Cases, Gaussian Constants, Optimal Scales, and When Rotation Hurts

**Problem:** H2 (Track H, priority 2). **Coordinator:** math-swarm-4-combinatorial-unification.
**Sources:** `notes/coord-4/h2_theory.md` (h2-theorist; full proofs and scripts),
`verify/h2_hadamard_e2m1_ref.py` and `benchmarks/h2_hadamard/RESULTS.md` (h2-numerics, 48 seeds).
**Test:** `verify/test_thm_h2_hadamard_e2m1.py` (11 tests, about 5 s).

## 0. Actionable summary

1. **Do not rotate unconditionally.** With per-block scales (`b = 16, 32`), a full randomized Hadamard
   transform (RHT) maps every input to the i.i.d. Gaussian error level, `κ_G(16) = 8.863e-3` and
   `κ_G(32) = 1.022e-2`. That is worse than no rotation for outlier channels (×1.4–2.5), sparse inputs
   (×11 up to ×8·10^4), smooth signals (×400), on-grid inputs (0 → κ_G), and even for i.i.d. t3, t5 and
   Laplace inputs under an exact amax scale at `b = 16` (×1.07–1.13).
2. **Guard (zero regression at any `n`, including 1024):** quantize both ways and keep the better, at
   1 bit per tensor and one extra quantization pass. Better still is 1 bit per block choosing between no
   rotation and a size-`b` RHT, which is never worse and gives 0.79× the per-tensor rule's error on
   Gaussian data. The cheap proxy "rotate iff Σ amax² drops" has regret up to 4.9×, and unbounded regret
   on sparse inputs. Do not use it.
3. **Scale.** The exact MSE-optimal scale gains 1.455× (`b = 16`) and 1.30× (`b = 32`) over amax/6, but
   costs about 171 operations per element against about 5. Use it offline (weights). Online, use
   *four-over-six* (the better of amax/6 and amax/4, about 19 ops per element), which captures 53% / 40%
   of the gain. A power-of-two (E8M0) scale must be **rounded up**. The OCP floor rule saturates 4.7% of
   elements and is the worst amax rule at `b = 16`.

## 1. Setting

Grid `G = {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}` with midpoints `μ = (.25, .75, 1.25, 1.75, 2.5, 3.5, 5)`
and half-widths `h_j`. `Q_s(v)_i = s·RN_G(v_i/s)`, saturating at ±6; scale `s = A/6`, `A = max|v_i|`
(exact), or `RN_(1,8,7)(A/6)` (`u = 2^-8`). Pipeline `T = H D/√n` (Sylvester `H`, random signs `D`),
`y = T x`, `x̂ = Tᵀ Q(y)`. `T` is orthogonal, so `‖x − x̂‖ = ‖y − Q(y)‖`. Tie rules (OCP ties-to-even, or
the shared quantizer's ties toward −∞) change only which code a tie maps to, never the error magnitude, so
every statement below holds for both.

## 2. Statements and proofs

**Claim 1 (exact per-block worst case).** With `k = b − 1`,
`R*(b) := sup_v ‖v − Q(v)‖²/‖v‖² = max{ k/(36 + 25k), k/(576 + k) }`, attained:
* for `b ≤ 23` by `(6, 5, …, 5)`;
* for `b ≥ 24` by `(6, .25, …, .25)`.

This gives `R*(16) = 5/137 = 0.0364964`, `R*(32) = 31/607 = 0.0510708`. With the `(1,8,7)`-rounded
scale the suprema are 0.0365224 and 0.0514629 (approached, not attained).

*Proof.* By homogeneity take `s = 1`. One entry equals 6 with error 0, and `t_i ∈ [0, 6]`. Dinkelbach:
`λ ≤ R*` iff `sup Σ φ_λ(t_i) ≥ 36λ` with `φ_λ(t) = e(t) − λt²`, which separates by coordinate.
* On the right half of a grid cell, `e` decreases while `λt²` increases, so the maximum is at the midpoint.
* On the left half, `φ_λ` is convex because `λ < 1`, so the maximum is at an endpoint or the midpoint, and
  `φ_λ(g) ≤ φ_λ(μ_prev)`.

So `sup φ_λ` is 0 or attained at a midpoint. Then `R* = max_j k·h_j²/(36 + k·μ_j²)`; within each width
class the smallest `μ` wins, and the two survivors compare as stated (`24k ≤ 540`). Midpoints are ties,
and both tie directions give error `h_j`. ∎

**Claim 2 (rotation and the worst case).**
(a) For every `D`, `‖x − x̂‖²/‖x‖² ≤ max_B err_B/‖y_B‖² ≤ R*(b)`, and an adversary knowing `D` attains
`R*(b)` with `x = D H y*/√n`, where `y*` tiles the worst block.
(b) Oblivious adversary: for `x = e_0 + e_1/11` (any `n ≥ b ≥ 2`) the rotated error is **exactly 1/61
for every `D`**, against 5.7e-5 unrotated.
*Proof of (b).* `y_i = (d_0 + d_1(−1)^i/11)/√n`. Each aligned block holds `b/2` entries of magnitude
`12/(11√n)` (the amax) and `b/2` of magnitude `10/(11√n)`, which sit exactly at `t = 5`, a tie with error 1.
That gives `1/(36 + 25)` per pair. ∎

**Claim 3 (exact block reduction and Gaussian limit).**
(a) Sylvester gives `H_n = H_{n/b} ⊗ H_b`, so block `r` of `y` is `H_b z^{(r)}/√n`, where
`z_q = Σ_c ε_{c,q} x_{cb+q}` are independent Rademacher sums over the residue classes of `x` mod `b`.
With an exact scale, `err(cy) = c²·err(y)`, so for every `n`:
`E_D ‖x − x̂‖²/‖x‖² = E err(H_b z) / (b‖x‖²)`.
Consequences: if `x` is supported on one residue class the error is exactly 0, and if `x ~ N(0, I)`
rotation is exactly neutral in distribution.
(b) If the residue energies equalise and `max x_j²/‖x‖² → 0`, the ratio tends to
`κ_G(b) = E err(g)/E‖g‖²` with `g ~ N(0, I_b)`. This follows from Lindeberg plus uniform integrability,
since `err ≤ R*‖y‖²`.
(c) Conditioning on the amax order statistic gives
`κ_G(b) = (b−1) ∫_0^∞ 2φ(m) (2Φ(m)−1)^{b−2} J(m) dm`, where
`J(m) = Σ_{g∈G+} 2[G_{sg}(s·hi_g) − G_{sg}(s·lo_g)]`, `s = m/6`, and
`G_a(t) = (1+a²)Φ(t) + (2a−t)φ(t)` is the antiderivative of `(t−a)²φ`.
The values are `κ_G(16) = 0.008863117222184` and `κ_G(32) = 0.010220448892727`; the test recomputes them
to 1e-11 and checks them against Monte Carlo.

**Claim 4 (exact MSE-optimal scale).** `L(s) = Σ(a_i − s·RN_G(a_i/s))²` is continuous and piecewise
quadratic, with at most `7b` breakpoints `a_i/μ_j`, and every breakpoint is a *concave* kink: the
one-sided derivatives jump by `−2sh(g + g′) < 0`. Hence every local minimiser is the interior vertex
`B/C` of one piece (`B = Σ a_i q_i`, `C = Σ q_i²`), and the global minimiser lies in `(0, 4A)`.

*Algorithm.* Sort the breakpoints; start with every `q = 6`; sweep, lowering one `q_i` per breakpoint;
take the clipped vertex on each piece. Cost `O(7b log 7b)`. For a format with `p` significant bits, only
the two format neighbours of each piece's clipped vertex need checking, because `L` is convex on a piece.

On Gaussian blocks the optimum gives `0.6875×` (`b = 16`) and `0.767×` (`b = 32`) the amax MSE. The ratio
`L(amax/6)/L(s*)` is unbounded: `(4, 3, …, 3)` is exact at `s = 1`.

**Claim 5 (adjoints, gate 1).**
(a) `Tᵀ = D H/√n`.
(b) With an exact amax scale, `Q` is piecewise **linear**, not piecewise constant. Locally (no ties,
unique amax index `j*`), `DQ(v) = (1/6)·q·sgn(v_{j*})·e_{j*}ᵀ`, of rank one, with `DQ(v)·v = Q(v)`. With a
`(1,8,7)`-rounded scale, `DQ = 0` almost everywhere.
(c) The straight-through cotangent is the identity: `x̄ = Tᵀ T x̂̄`.
(d) With the optimal scale, `Q*(v) = (u·v)u` with `u = sgn(v)⊙q/‖q‖`, so
`min_s L = ‖v‖² − (u·v)²` and `∇_x min_s L(Tx, s) = 2(x − x̂*)`.

Machine checks: central differences against the rank-one Jacobian, and of the locally quadratic
optimal value, at steps chosen so that no tie is crossed. Both maps are exactly linear or quadratic
there, so the difference quotients are exact up to rounding; max error < 1e-11 in binary64.

**Claim 6 (FWHT in `(1,8,7)` storage, fp32 accumulation).** `RN_8(fl_32(a ± c)) = RN_8(a ± c)` for
`(1,8,7)` operands:
* if the exponent gap is ≤ 15 the sum fits in 24 bits;
* otherwise both values lie within half an ulp of `a`.

So every butterfly carries one relative error `≤ u`. Each stage multiplies norms by exactly `√2`, which
gives `‖ŷ − y‖/‖y‖ ≤ (1+u)^{m+1} − 1` for even `m` (`m = log2 n`; one extra multiply for odd `m`):
0.0438 at `n = 1024`, 0.0685 at `n = 32768`. Observed errors are 6–9× smaller and grow like `√m·u`. The
effect on the end-to-end relative MSE is ≤ 0.8%.

**Claim 7 (rotation hurts iff …).** By claim 3(a), rotation hurts in expectation iff the unrotated
relative MSE is below `E err(H_b z)/(b‖x‖²)`. In the delocalised limit that threshold is `κ_G(b)`.
Smooth, sparse, few-level and on-grid inputs fall below it; heavy tails under power-of-two scales lie
above it. The 1-bit guards of §0 are never worse than either branch, by construction.

## 3. Complexity, bytes and the guard at `n = 1024..32768`

Encoder costs per element:
* FWHT: `log2 n` additions for the full transform (10–15), or `log2 b` for the size-`b` variant;
* quantization: amax 5.1 ops, four-over-six 19.3, exact optimal 171.

Output bytes: `n/2` code bytes plus `n/b` scale bytes (E8M0) or `4n/b` (fp32 scale), i.e. 4.5 bits per
element (`b = 16`, E8M0) against 16 bits per element for `(1,8,7)`. Full table: `benchmarks/h2_hadamard/RESULTS.md`
§7; the pytest JSON reprints the counts.

The per-tensor guard adds one quantization pass and one FWHT, `(5.1 + log2 n)·n` ops. At `n = 1024` that
is 15.1 ops per element, and the guard is never worse than either branch. The per-block guard costs one
size-`b` FWHT per block, `log2 b ≤ 5` additions per element, plus one bit.

## 4. Not proven / open

* No convergence rate to `κ_G` at finite `n`.
* The worst Gaussian limit over residue energies: uniform energy is not the worst (up to 0.0106 at
  `b = 32`, numerical).
* The exact oblivious worst case, known to lie in `[0.01925, R*]`.
* The worst case under the optimal scale, in `[0.0242, R*]` for `b = 16`.
* The optimal-scale gains and the E4M3/E8M0 constants are Monte Carlo (standard error about 0.15%).

## 5. Relation to prior work

`notes/coord-4/literature/prior_art_H2_D3.md`.

* **Known.**
  * Randomized Hadamard incoherence for low-bit quantization (QuaRot, QuIP#, SpinQuant, HadaCore).
  * The sub-Gaussian proxy `‖x‖²/n` and the union bound on block amax (QuIP#; Jokar 2026 survey).
  * Per-block FP4 with E8M0 or E4M3 scales, and clipping under the OCP floor rule (Tseng et al. 2025).
  * **The exact global MSE-optimal continuous scale by breakpoint enumeration** (Idelbayev et al., CVPR
    2021). Claim 4's algorithm is therefore not new; only the concave-kink observation, which reduces
    each piece to its vertex, is offered as a short proof.
  * Exact sweeps over E4M3 scales, and measured gains (ScaleSearch, ScaleSweep, Four Over Six).
  * One RHT failing to Gaussianize (Ben-Basat et al. 2026).
  * Asymptotic and empirical evidence that rotation can hurt at `G = 16`.
* **Not found in the sources read, so offered as new:**
  1. the closed-form worst case `R*(b)` with its maximisers;
  2. the exact block reduction (claim 3a) that makes the rotated pipeline a `b`-dimensional problem
     driven by residue-class energies, with its two exact consequences;
  3. `κ_G(b)` by exact quadrature to 16 digits;
  4. the exact 1/61 oblivious construction, a single-vector proof that rotation can hurt for every `D`;
  5. the rank-one Jacobian of the exact-scale quantizer (claim 5b);
  6. the never-worse 1-bit guards, with measured regret of the cheap proxy.
