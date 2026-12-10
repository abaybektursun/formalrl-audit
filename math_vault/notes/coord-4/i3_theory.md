# I3 theory: block-128 E4M3 replay compression and single-pass global L2 norm and clip

Author: h2-theorist (coord-4). Scripts: `scratch/coord-4/i3-theorist/` (`e4m3_block.py`, `drift.py`,
`monoid.py`, `clip_adjoint.py`). Labels: **[PROVED]** = proof here; **[NUM]** = measured only.
E4M3 = OCP E4M3FN as in `verify/g_storage_formats.py` (`rn_e4m3`/`sr_e4m3`): 4 significant bits, u = 2^-4,
normal range [2^-6, 448], subnormal step 2^-9, saturating at 448. A block is b = 128 contiguous elements with
stored value Q(v) = s · E4M3(v/s).

**Recommended setting: real scale s = RU_(1,8,7)(amax/448) (rounded UP) + SR for dispatch/combine replay buffers.**
Cost: 8 + 16/128 = 8.125 bits/elem, which is 1.97x smaller than (1,8,7). A power-of-two scale (8-bit exponent)
costs 8.0625 bits (1.98x); an fp32 scale costs 8.25 bits (1.94x).

## 1. Error of block-128 E4M3 with an amax scale

Scale rules (none of them saturate, so SR stays exactly unbiased):

| rule | definition | amax/s |
|---|---|---|
| real | s = amax/448 (exact) | = 448 |
| pow2 | s = 2^ceil(log2(amax/448)) | in (224, 448] |
| r187u | s = RU_8(amax/448) (round up to (1,8,7)) | in [444.53, 448] |

**Do not RN-round the scale.** With s = RN_8(amax/448), amax/s can reach 448(1+2^-8), and the clamp to 448
biases SR by up to amax·2^-8 per block.

**Per element [PROVED, see g1_precision_budget A4/B and checked here to ratio 1.000]:**
* RN: |Q(v) - v| <= max(u|v|/(1+u), 2^-10 s). The relative error 1/17 is attained at the first midpoint of a binade.
* SR: E Q(v) = v and Var Q(v) = h^2 p(1-p) <= max(u^2 v^2, 2^-20 s^2).
* The subnormal range |v| < 2^-6 s = amax/28672 has only an absolute guarantee (up to 100% relative error),
  but it holds only 0.008% (Gaussian) to 3.5% (log-normal heavy tail) of elements and a negligible share of the energy.

**Worst block, RN [PROVED].** The Dinkelbach argument of `h2_theory.md` Theorem 1 applies (max over cell
midpoints; the amax element is exact):
* real: R*(b) = (b-1)·256 / (448^2 + (b-1)·272^2). For b = 128 this is **0.0033878** (relative RMS 5.82%),
  from (448, 272, ..., 272). The top-binade midpoint 272 wins for every b.
* pow2: R* = (1/17)^2 = **0.0034602**, attained by a constant block at 272·s. Here the amax element is not exact.
* r187u: sup **0.0033902**.

**Mean square, ratio of expectations** E||v - Q(v)||^2 / E||v||^2 [NUM, 20,000 blocks of 128, log-uniform block scale]:

| data | real RN | real SR | pow2 RN | pow2 SR | r187u RN | r187u SR |
|---|---|---|---|---|---|---|
| Gaussian | 6.62e-4 | 1.32e-3 | 7.03e-4 | 1.41e-3 | 6.63e-4 | 1.34e-3 |
| Student t3 | 4.97e-4 | 1.00e-3 | 7.00e-4 | 1.39e-3 | 5.01e-4 | 1.05e-3 |
| Laplace | 6.17e-4 | 1.23e-3 | 7.04e-4 | 1.41e-3 | 6.19e-4 | 1.26e-3 |
| log-normal heavy | 7.6e-5 | 1.5e-4 | 6.9e-4 | 1.26e-3 | 8.5e-5 | 2.6e-4 |

SR costs exactly 2x RN at leading order (h^2/6 against h^2/12). Real or r187u scales beat pow2 by 6% (Gaussian)
up to 9x (heavy tails, where the energy sits in outliers that land exactly on 448). The pow2 values match the
Benford closed forms in g1_precision_budget (7.02e-4 / 1.406e-3).

## 2. Backward pass-through: unbiasedness, variance, drift

**Theorem 2.1 [PROVED].** With SR and any non-saturating scale above, the scale depends only on amax, which is
unaffected by the rounding draw, and E Q(v) = v holds elementwise. Therefore:
(a) the straight-through cotangent v_bar = Q_bar (the identity) is the exact Jacobian of v -> E Q(v) = v;
(b) every consumer that is **linear** in the stored tensor is unbiased, E g_hat = g. This covers the combine
buffer (gate-weight gradient <y_e, dout>) and the linear factor X^T dZ of a weight gradient;
(c) for g = sum_t x_t d_t^T, E||g_hat - g||_F^2 = sum_t sum_i Var Q(x_ti) ||d_t||^2 <= u^2 sum_t ||x_t||^2 ||d_t||^2
(plus the subnormal term), so the **per-step** relative RMS error is <= u/sqrt(C), typically sqrt(kappa_SR/C).
Here C = ||g||_F^2 / sum_t ||x_t||^2 ||d_t||^2 is the coherence.

**Nonlinear replay (dispatch buffer -> expert MLP recompute).** SR bias is second order:
E g_hat - g = (1/2) sum_i Var_i d^2g/dx_i^2 + O(h^3), so it is about (1/2) kappa_SR × (curvature factor) [PROVED form;
size NUM]. RN error is deterministic and first order: Dg[Q_RN(X) - X], heuristically sqrt(kappa_RN/C) when the
rounding errors are uncorrelated with the cotangent.

Measured (`drift.py`: X 4096x256 with channel-scale spread, W1 256x512, SiLU, W2 512x256; SR bias estimated with
24 draws and a first-order control variate):

| dY | C | grad | RN drift (= error) | SR per-step | **SR drift** |
|---|---|---|---|---|---|
| incoherent | 1.0 | dW1 / dW2 / dX | 3.1e-2 / 2.6e-2 / 1.8e-2 | 4.3e-2 / 3.6e-2 / 2.5e-2 | 4.7e-4 / 4.9e-4 / 4.2e-4 (±1-2e-4) |
| coherent Y+0.3n | 24 | dW1 / dW2 / dX | 5.6e-3 / 2.2e-3 / 1.0e-2 | 8.0e-3 / 3.3e-3 / 1.4e-2 | 1.7e-4 / **8.5e-4** / 2.7e-4 |

These are real-scale values; pow2 is 6–31% worse in every cell (dW2 coherent SR drift 9.6e-4).

**When is drift < 1e-3 attainable**
1. **SR + non-saturating scale + linear consumer: always, exactly 0** [PROVED]. This covers the combine buffer and the X^T(·) factors.
2. **SR + nonlinear replay: yes in all tested cases (max 8.5e-4 real, 9.6e-4 pow2)**, but with little margin and no uniform guarantee [NUM].
   Use the real/r187u scale (about 10% lower than pow2).
3. **RN: not attainable in general.** Drift is 2e-3 to 3e-2 measured. It reaches 1e-3 only if C >= kappa_RN·10^6 ≈ 660 (Gaussian) [heuristic].
   RN errors are systematic: replaying the same buffer gives the same error every time.
   Data point from h2-numerics: for a highly coherent input (A = 1 + 0.3N, mean-shifted, so C is large), RN drift
   is 1.16e-3 with pow2 and < 1e-3 with the real scale. This is consistent with the C-threshold heuristic: RN only
   approaches 1e-3 at high coherence, and the real scale is needed even then. Borderline, so do not rely on RN.
4. **Per-step error < 1e-3** (not drift) needs C >= kappa_SR·10^6 ≈ 1300 (Gaussian), or C >= 3906 for the rigorous u^2 bound.
   Otherwise SR per-step noise of 0.3–4% is zero-mean minibatch-like noise, and it averages as 1/sqrt(steps).

## 3. Scaled sum-of-squares monoid for the global L2 norm and clip [PROVED]

**State and operation.** The state (k, q) has k an integer and q >= 0 in fp32, and represents 4^k q.
* Leaf x != 0: x = m 2^k with m in [1/2, 1) (frexp), q = fl(m^2) in [1/4, 1). Zero becomes (K_MIN, 0).
* Combine: (k1,q1) ⊕ (k2,q2) = (k, fl(q1 4^(k1-k) + q2 4^(k2-k))), with k = max(k1,k2).
* Finish: norm = ldexp(fl(sqrt q), k).

**Associativity.** phi(k,q) = (k, 4^k q) is injective, and it maps ⊕ onto the commutative monoid (max, +) on Z × R.
Hence ⊕ is exactly associative and commutative in real arithmetic, with identity (K_MIN, 0).
In fp32 it is associative only up to the bound below (5 tree orders differ in the last bit), so **fix the reduction
tree for bitwise reproducibility.**

**No overflow, no harmful underflow.**
* Scaling by 4^(-Δk) is exact (a power of two) unless the result is subnormal.
* For nonzero states, 1/4 <= q <= N (number of leaves), so q never overflows or underflows. k fits in int16 (fp32 exponents lie in [-148, 128]).
* Terms lost to underflow are each below 2^-126 relative to 4^k, a total relative loss of at most N·2^-124.
* The final norm overflows only if the true norm exceeds FLT_MAX.

Checked: inputs spanning 2^-149 to 2^121 (plain fp32 sum x^2 gives **inf**) and inputs near 2^-140 (plain fp32
gives **0**; the monoid matches the exact norm to 1e-8).

**Error bound.** All terms are nonnegative, and the roundings are 1 per leaf square plus 1 per add level. With a
tree of depth d (pairwise across all tiles and arrays, d = ceil log2 N):
|S_hat - S| <= gamma_(d+1) S, where gamma_j = j u/(1 - j u) and u = 2^-24. Then

  `|norm_hat - norm|/norm <= ((d+1)/2 + 1) u`,   `|c_hat - c|/c <= ((d+1)/2 + 2) u`  for c = min(1, tau/(norm+eps)).

For N = 2^34 parameters this is about 1.1e-6 for the norm. Measured errors are at most 0.16x the reduction bound
over 90 random trees and 2–5 arrays. A sequential (non-tree) loop of length L inside a tile replaces d by L,
so tiles should reduce with a SIMD tree.

**Zero-sync schedule.** One pass per array writes one (k, q) state per tile (8 bytes) to a device buffer. A single
small kernel folds all states in a fixed order and writes c = min(1, tau/(norm + eps)) to device memory. The optimizer
kernel reads c as a device scalar, so there is no `.item()` and no host branch. Fusing the multiply into the optimizer
means the clip adds no extra read pass beyond the norm read.

**Adjoint of the clip map.** In practice it is **not differentiated**: clipping is applied to gradients outside
the autograd graph. If it is needed, let n = ||g||, g_hat = g/n and c = tau/(n+eps). Then y = c g has
J = I for n + eps < tau, and for n + eps > tau

  `J = c I - (tau n/(n+eps)^2) g_hat g_hat^T` (symmetric), so `g_bar = c y_bar - (tau n/(n+eps)^2) g_hat (g_hat · y_bar)`.

It is not differentiable at n + eps = tau. FD check: 4e-10 at n = 0.5, 3 and 100 (`clip_adjoint.py`).

## 4. Not done / not proven
* No uniform bound on the SR bias for nonlinear replay. Only the second-order form is given; the < 1e-3 claim
  rests on the test above.
* The RN drift criterion C >= 660 is a heuristic (uncorrelated rounding errors).
* No measurement on real training traces of the coherence C; it decides whether per-step error < 1e-3 is reachable.
* A second-order SR bias correction (subtracting (1/2) f''(Z) Var_hat(dZ)) was not tried.

## 5. Alignment with `impl/i3_fp8_replay_and_fused_norm.py` / `verify/i3_fp8_ref.py` (h2-numerics)
* **`scale="pow2"`** (E8M0 byte, k = min{k : amax <= 448·2^k}) is exactly the pow2 row above: no saturation,
  x/s and q·s are exact, worst case (1/17)^2, Gaussian 7.03e-4 (RN) / 1.41e-3 (SR).
* **`scale="fp32"`** = fl32(amax/448) can be 2^-24 below amax/448, so amax/s can exceed 448 by about 448·2^-24.
  satfinite then clamps it, and the SR bias is at most about 2^-23·amax per block (relative 1e-7). That is negligible, but
  strictly not unbiased. Use RU (or the r187u rule) if exact unbiasedness is asserted in a test.
  **Update:** the impl now rounds fl32(amax/448) UP to the next binary32 when s·448 < amax. That removes saturation,
  so SR is exactly unbiased (up to the 16-bit SR resolution).
* **Their SR uses 16 random bits**, so it is unbiased only up to 2^-16·h per element (h = local gap), which is about
  2^-20 relative. This is far below the 1e-3 target.
* **Their norm leaf is one tile of L = 8192 elements**: e = frexp exponent of the tile amax, q = sum (x 2^-e)^2 in
  binary32, so 1/4 <= q <= L. The combine is identical to Section 3. The bound becomes
  `|norm_hat - norm|/norm <= ((1 + d_tile + d_tree)/2 + 1) u`, where d_tile is the depth of the in-tile sum.
  * Pairwise/tree sum: d_tile = 13, so N = 2^34 (d_tree = 21) gives (35/2 + 1)·2^-24 = 1.1e-6.
  * A single-accumulator sequential loop: d_tile = 8191, so the bound is 2.4e-4.
  Use a tree reduction (`tl.sum`, `np.sum` pairwise) inside the tile. Squares (x 2^-e)^2 below 2^-149 underflow,
  losing at most L·2^-149 relative to q >= 1/4.
