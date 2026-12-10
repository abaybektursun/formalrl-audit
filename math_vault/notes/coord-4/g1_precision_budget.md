# G1 precision budget (claim T5) and G2 exactness horizon — floating-point analysis

Authors: coord-4 precision analyst (g-precision) wrote Parts A, B and the first version of Part C;
g-precision-proof re-checked every proof, added A7, B8, B9, rewrote C3 for general `(p, s)` with the
multi-bin invariant spelled out, and added the exhaustive multi-bin search (C3.5) and
`verify/g1_precision_checks.py`. Code: `verify/g_storage_formats.py`, `verify/g1_precision_ref.py`,
`verify/g1_precision_checks.py`. Experiments (all re-runnable, seeds fixed):
`scratch/coord-4/g-precision/exp_a_formats.py`, `exp_b_final.py`, `exp_c_bfd.py`, `exp_c_mini.py`
(JSON outputs next to them); `scratch/coord-4/g-precision-proof/bfd_horizon_exhaustive.cpp`,
`bfd_horizon_memo.cpp` (exhaustive Part C search, outputs `*.jsonl` next to them).
Fast checks for a pytest wrapper: `verify/g1_precision_checks.py` (`run_all()`, 3.2 s; function list in B9).

Every statement is tagged **[PROVED]** (proof given here) or **[MEASURED]** (numbers only).
After each statement: "verified by `<function>`: `<numbers>`". Standard errors are 1-sigma.

## 0. Bottom line for T5

1. The additive budget `sum_i eps_i^2 <= E_max` is legitimate **only under stochastic rounding (SR)**,
   and it is a statement about the **first-order variance**: `E|F|^2 = sum_i eps_i^2` exactly, where
   `F = sum_i A_i d_i` is the linearised gradient error (B3). Measured `E|g~-g|^2 / sum eps_i^2`:
   1.000 +- 0.002 over 25 chain/assignment configurations at 20,000 draws, the worst being
   1.0128 +- 0.0017 (all-E4M3, N = 6), a real second-order effect (B7).
2. Under round-to-nearest (RN) the budget is **false**: errors are deterministic and can add coherently.
   Explicit example (N = 12, width 64): RN error = 27.71 x `sqrt(sum eps_i^2)`, i.e. 768 x the squared
   budget; the factor is exactly `sqrt(N n)` and is the worst possible (B5, `kills/KILL-G1-P1-...`).
   The correct RN constraint is linear: `sum_i eps_i^RN <= sqrt(E_max)`.
3. Even under SR the law is first-order. The rounding **bias is second order but deterministic**, and in
   weight-tied / steady chains it adds coherently: `E|g~-g|^2 = sum eps_i^2 + |sum_i b_i|^2 + ...`.
   Measured on a tied fixed-point chain with E4M3: ratio 1.014, 1.045, 1.205, 1.870 +- 0.011 at
   N = 12, 48, 192, 768 (B8, `kills/KILL-G1-P2-...`). For (1,8,7) the same term is 2^8 times smaller.
4. Condition number is **not** what breaks the law: with activations of size O(1) the first-order law
   stays within 4.8% (E4M3) and 0.30% ((1,8,7)) for kappa from 1 to 1e8 (B8). What breaks it is
   (gap) x (curvature of the stage backward map) and chain length.
5. `e_i(X) = 0` in SPEC G1 is not right: the "exact 16-bit" store is (1,8,7) and has
   `eps_i^2(X) = eps_i^2(Q) / 256` (measured per-stage ratio 187 to 320). 256 X-stages cost one Q-stage.

---------------------------------------------------------------------------------------------------
## Part A — storage rounding

### A0. Formats and conventions

A format with `t` fraction bits has precision `t+1`; in the binade `[2^e, 2^(e+1))` its grid gap is
`h = 2^(e-t)`. For a real `x` let `lo <= |x| < lo + h` be the enclosing grid cell and
`p = (|x| - lo)/h in [0,1)` (`g_storage_formats.cell`).

| | (1,8,7) "X", exact-16bit | E4M3 "Q", quantized-8bit |
|---|---|---|
| fraction bits t | 7 | 3 |
| **unit roundoff u = 2^-(t+1)** (Higham; RN bound) | 2^-8 | 2^-4 |
| **ulp(1) = 2u = 2^-t** (machine epsilon; SR/directed bound) | 2^-7 | 2^-3 |
| exponent range of normals | 2^-126 .. 2^127 | 2^-6 .. 2^8 (bias 7, field 1..15) |
| smallest subnormal / normal | 2^-133 / 2^-126 | 2^-9 = 0.001953125 / 2^-6 = 0.015625 |
| largest finite | (2 - 2^-7) 2^127 = 3.3895e38 | 1.75 x 2^8 = 448 (code S.1111.110; S.1111.111 is NaN) |
| overflow | to +-inf (IEEE, as in `float_formats`) | **saturate** to +-448 (no infinities) |
| distinct finite values | — | 253 |

**Convention warning.** `CLAUDE.md` writes "u = 2^-7" for (1,8,7). That is the *ulp* convention
(`2u` in the table). With Higham's convention used here, `u = 2^-8` for (1,8,7) and `u = 2^-4` for E4M3.
Both statements are true for different rounding modes: RN has relative error `<= u/(1+u)`, SR has
relative error `< 2u` (A4). A theorem document must say which one it means.

E4M3 has a dynamic range of only `448 / 2^-9 = 2^17.8`, so tensors are stored as `s * E4M3(x / s)`
with a per-tensor power-of-two scale `s` such that `max|x|/s in (224, 448]` (`pow2_scale`; exact).
Elements with `|x| < 2^-6 s` (i.e. below `max|x| * 2^-14.8`) sit on the constant-gap subnormal grid
`2^-9 s`; RN flushes `|x| <= 2^-10 s` to zero, SR remains unbiased.

verified by `exp_a_formats.py` (A0 block): 253 distinct finite codes, max 448, min positive 2^-9;
`decode(encode(v)) == v` on all; `rn_e4m3` is a nearest grid point on 60,000 samples and ties go to
the even code on all 252 midpoints; saturation `449, 470, 1e9, inf -> 448`, `-1e9 -> -448`;
underflow `2^-10 -> 0`, `1.0001 x 2^-10 -> 2^-9`.

### A1. Stochastic rounding moments [PROVED]

**Statement.** SR maps `x` (with `|x| <=` largest finite) to `sign(x)(lo + h)` with probability `p` and to
`sign(x) lo` with probability `1-p`. With `d = SR(x) - x`:

    E[d] = 0,   Var[d] = h^2 p (1-p) <= h^2/4,   E[d^3] = sign(x) h^3 p (1-p)(1-2p),   |d| < h.

**Proof.** For `x > 0`: `d = h(1-p)` w.p. `p`, `d = -hp` w.p. `1-p`. `E d = hp(1-p) - hp(1-p) = 0`;
`E d^2 = h^2[p(1-p)^2 + (1-p)p^2] = h^2 p(1-p)`; `E d^3 = h^3[p(1-p)^3 - (1-p)p^3] = h^3 p(1-p)(1-2p)`.
For `x < 0` the magnitude is rounded, so `d -> -d`. The cell may be the last one of a binade
(`lo + h = 2^(e+1)`) or a subnormal cell; nothing in the argument uses the binade. QED

verified by `exp_a_formats.py` (`sr_check`, 20,000 draws per value): E4M3, 368 values incl. subnormal
range, both signs and binade boundaries: rms z-score of the mean 0.983 (max |z| 3.44), pooled
variance ratio 1.0020, rms z of the variance 0.973. Exact (1,8,7) version, 306 values in
[1e-30, 1e30]: 1.021 (max 3.02), 0.9999, 1.050.

### A2. What `float_formats.sr_1_8_7` does bit-wise [PROVED + enumerated exactly]

The function casts to binary32, adds a uniform 16-bit integer `r in {0..65535}` to the 32-bit
pattern, and clears the low 16 bits.

**Statement.** (a) For every finite binary32 input `x`, `sr_1_8_7` is **exactly** unbiased SR onto the
(1,8,7) grid: with `f` = low 16 bits of the pattern, `P(round away from 0) = f / 2^16 = p` exactly;
this holds for negative inputs, at binade boundaries, and for subnormals; `Var = h^2 p(1-p)` exactly.
(b) In the top cell (`|x|` above the largest (1,8,7) number, `3.3895e38`) the upward outcome is `+-inf`
(probability `p`). (c) For a binary64 input `x` that is not a binary32 number,
`E[sr_1_8_7(x)] = fl32(x)`, so the bias is exactly `fl32(x) - x`, bounded by `2^-24 |x| = 2^-17 h`
in the normal range. Consequences: an `x` within `2^-17 h` of a grid point is rounded
deterministically (its true SR variance is lost), and `|x| < 2^-150` always returns 0 (relative bias -100%).

**Proof.** (a) The binary32 pattern is sign | 8 exponent bits | 23 fraction bits and is sign-magnitude:
the 31 low bits, read as an integer `B`, are a monotone function of `|x|`, and two patterns with the
same top 15 magnitude bits (same (1,8,7) cell) have the same exponent, so within a cell
`|x| = lo + (f / 2^16) h`, i.e. `p = f / 2^16`. `(B + r)` carries into bit 16 iff `r >= 2^16 - f`, which
happens for exactly `f` of the `2^16` values of `r`; a carry produces the pattern of `lo + h` (also
across a binade or subnormal/normal boundary, because `B` is monotone in `|x|` and consecutive
(1,8,7) numbers differ by one unit of bit 16). The sign bit is untouched because `B + r < 2^31` unless
the result is the `inf` pattern (b). So the outcome is the two-point law of A1 with the exact `p`.
(c) The first operation is the cast; afterwards (a) applies to `fl32(x)`. `|fl32(x) - x| <= 2^-24 |x|`
is the binary32 RN bound and `h >= 2^-7 |x| / 2`... precisely `h > 2^-8 |x|`, giving `< 2^-16 h`;
the sharper `2^-17 h` holds because binary32 spacing in the cell is exactly `2^-16 h`. QED

No bias exists for negative numbers (the feared two's-complement truncation bias does not occur:
the format is sign-magnitude), and none at binade boundaries.

verified by `g_storage_formats.sr187_exact_moments` (runs the REAL `sr_1_8_7` on an enumerating
generator, all 65,536 noise words): 14 special binary32 inputs (generic +-, just below/above 2 with
both signs, last cell of a binade, power of two, grid point, midpoint, +-subnormal, tiny normal, +-0)
and 400 random binary32 inputs of both signs in [1e-30, 1e30]: `mean - x = 0.0` exactly and variance
`= h^2 p(1-p)` (max relative deviation 0.0) in every case. 400 random binary64 inputs:
`mean - x == fl32(x) - x` exactly in all 400; max relative bias 5.66e-8 (bound 2^-24 = 5.96e-8),
max 7.2e-6 gaps (bound 2^-17 = 7.6e-6). `x = 1 + 2^-24`: output is deterministically 1.0, bias exactly
`-2^-24`. `x = 1 + 2^-25`: variance 0 instead of 2.33e-10. `x = 1e-46`: mean 0. `x = fl32(3.4e38)`:
`P(inf) = 0.787567 = p`.

**Practical size.** The (c) bias is `2^-16` of the SR standard deviation; it matters only after averaging
more than about `2^32` draws, or after `2^32` coherent stages. It is irrelevant for the budget, but
"exactly unbiased" is true only for binary32 inputs. `sr_187_exact` in `g_storage_formats.py` is
unbiased for binary64 inputs (up to the `2^-53` resolution of `rng.random()`).

### A3. `float_formats.rn_1_8_7` on binary64 input is a double rounding [PROVED by example + MEASURED]

For binary32 inputs `rn_1_8_7` is the correctly rounded RN-even (0 differences from `rn_187_exact` on
2,000,000 random binary32 inputs). For binary64 inputs it computes `RN_187(RN_32(x))`:
`x = 1 + 2^-8 + 2^-40` lies above the (1,8,7) midpoint, yet `RN_32(x) = 1 + 2^-8` is a tie and goes to
the even neighbour 1.0 instead of `1 + 2^-7`. The error bound degrades from `h/2` to
`h/2 + 2^-24|x|`, i.e. `u -> u(1 + 2^-16)`.

verified by `exp_a_formats.py`: wrapper returns 1.0, exact returns 1.0078125, wrapper error
`= 1.0000000002 u`; 19 of 2,000,000 random binary64 inputs round differently (expected rate about 1e-5).

### A4. Worst-case relative error [PROVED]

**Statement.** In the normal range, `sup |RN(x) - x| / |x| = u/(1+u)`, attained at `x = 2^e (1 + u)`
(the first midpoint of a binade): `1/257 = 3.8911e-3` for (1,8,7), `1/17 = 5.8824e-2` for E4M3.
For SR, `|SR(x) - x| / |x| < 2u` and the supremum `2u` (`2^-7`, `2^-3`) is approached for `x -> 2^e` from
above rounded up (with probability `-> 0`).

**Proof.** For `|x| = 2^e m`, `m in [1,2)`: `|RN(x) - x| <= h/2 = 2^e u`, so the ratio is `<= u/m` — but
for `m < 1 + u` the nearest grid point is `2^e` and the error is `2^e (m - 1)`, ratio `(m-1)/m`, increasing
in `m`; for `m >= 1+u` the ratio is `<= u/m <= u/(1+u)`. Both branches meet at `m = 1+u`. SR: `|d| < h =
2^e 2u <= 2u|x|`, and `d/x -> 2u` as `m -> 1+`. QED

verified by `exp_a_formats.py`: `|RN(1+u) - (1+u)|/(1+u)` = 0.0588235294 (E4M3), 0.0038910506
((1,8,7)); max over 4e6 log-uniform samples 0.0588233 / 0.0038910 (RN), 0.12456 / 0.0077988 (SR).

### A5. Mean-square relative error, closed forms [PROVED] and Monte-Carlo [MEASURED]

Let the significand `m in [1,2)` be uniform (density 1) or Benford / log-uniform (density `1/(m ln 2)`);
`eps = 2^-t`, cells `[a_k, b_k)`, `a_k = 1 + k eps`, `b_k = a_k + eps`, `c_k = (a_k+b_k)/2`,
`k = 0..2^t - 1`. Define `MSRE = E[((fl(x) - x)/x)^2]` (for SR the expectation includes the draw).

    SR, uniform :  sum_k [ (a_k + b_k) ln(b_k/a_k) - 2 eps ]
    SR, Benford :  (1/ln 2) sum_k [ (b_k/a_k - a_k/b_k)/2 - ln(b_k/a_k) ]  =  (1/(2 ln 2)) sum_k (b_k/a_k - a_k/b_k)  -  1
    RN, uniform :  sum_k [ F(a_k; a_k, c_k) + F(b_k; c_k, b_k) ],   F(g; x1, x2) = [ x - 2 g ln x - g^2/x ]_{x1}^{x2}
    RN, Benford :  (1/ln 2) sum_k [ G(a_k; a_k, c_k) + G(b_k; c_k, b_k) ],   G(g; x1, x2) = [ ln x + 2g/x - g^2/(2x^2) ]_{x1}^{x2}

**Proof.** SR: conditional on `m` in cell `[a,b)`, the mean-square error is `(m-a)(b-m)` (A1 with `h = eps`,
`p = (m-a)/eps`). `int_a^b (m-a)(b-m)/m^2 dm = [-m + (a+b) ln m + ab/m]_a^b = (a+b) ln(b/a) - 2(b-a)`;
`int_a^b (m-a)(b-m)/m^3 dm = [-ln m - (a+b)/m + ab/(2m^2)]_a^b = (b^2-a^2)/(2ab) - ln(b/a)`, and
`sum_k ln(b_k/a_k) = ln 2`. RN: the error is `m - a` on `[a,c)` and `b - m` on `[c,b)`;
`int (m-g)^2/m^2 dm = m - 2g ln m - g^2/m` and `int (m-g)^2/m^3 dm = ln m + 2g/m - g^2/(2m^2)`. QED

Leading order (`eps -> 0`): `MSRE ~ (eps^2/12) E[m^-2]` for RN and `(eps^2/6) E[m^-2]` for SR, with
`E[m^-2] = 1/2` (uniform) and `3/(8 ln 2) = 0.5410` (Benford). In units of `u^2`: RN `u^2/6` and
`u^2/(8 ln 2) = 0.1803 u^2`; SR exactly twice that at leading order.

| MSRE | (1,8,7) closed form | in u^2 | MC (4e6), z | E4M3 closed form | in u^2 | MC (4e6), z |
|---|---|---|---|---|---|---|
| SR, Benford | 5.503403e-6 | 0.36067 | 5.4994e-6, -1.09 | 1.406151e-3 | 0.35997 | 1.40586e-3, -0.32 |
| SR, uniform | 5.086245e-6 | 0.33333 | 5.0815e-6, -1.39 | 1.300902e-3 | 0.33303 | 1.30007e-3, -0.95 |
| RN, Benford | 2.751686e-6 | 0.18033 | 2.7504e-6, -0.93 | 7.020537e-4 | 0.17973 | 7.02369e-4, +0.87 |
| RN, uniform | 2.543116e-6 | 0.16667 | 2.5398e-6, -2.50 (*) | 6.500088e-4 | 0.16640 | 6.50094e-4, +0.25 |

verified by `g_storage_formats.msre_closed_form` (40-digit mpmath) against `exp_a_formats.py`
Monte-Carlo, table above. (*) The one |z| = 2.5 was re-run with a fresh seed and 16e6 samples
(`run_selfchecks.py`): MC 2.543851e-6 +- 6.7e-10, z = +1.10; it was a fluctuation.

The RN rows are averages over an *assumed* distribution of the significand. They are not a variance of
anything random once the activation is fixed (see B5).

### A6. Absolute form used by the budget [PROVED]

Per element, with `h` the gap at `x`: SR `E d^2 = h^2 p(1-p)` (exact); averaged over `p` uniform,
`h^2/6`; RN with `p` uniform, `h^2/12`; worst cases `h^2/4` (SR, `p = 1/2`) and `h^2/4` (RN, `|d| = h/2`).
Since `2^-(t+1)|x| < h <= 2^-t |x|` in the normal range, `u^2 x^2 < h^2 <= 4u^2 x^2`.

### A7. Error model of the three G1 choices, in terms of u [PROVED from A0-A6]

`d = stored - x` per element. `s` is the E4M3 per-tensor power-of-two scale (`max|x|/s in (224, 448]`).

| choice `y` | format | `u` | RN: sure bound | SR: mean, variance, sure bound | `e_i(y)` used in Part B |
|---|---|---|---|---|---|
| R (recompute) | none | — | `d = 0` | `d = 0` | 0 |
| X ("exact 16-bit") | (1,8,7) | `2^-8` | `|d| <= u|x|/(1+u)` normal range; `|d| <= 2^-134` subnormal | `E d = 0` (binary32 input, A2), `Var d = h^2 p(1-p) <= h^2/4 <= u^2 x^2`, `|d| < 2u|x|` | `eps_i^2` with `t = 7` |
| Q (8-bit) | E4M3 + scale `s` | `2^-4` | `|d| <= max(u|x|/(1+u), 2^-10 s)` | `E d = 0`, `Var d <= max(u^2 x^2, 2^-20 s^2)`, `|d| < max(2u|x|, 2^-9 s)` | `eps_i^2` with `t = 3` |

Notes. (i) The absolute E4M3 term comes from the constant subnormal gap `2^-9 s` for `|x| < 2^-6 s`;
with the scale rule `2^-10 s < max|x| / 229376 = 2^-17.8 max|x|`, so it is negligible unless the tensor has
a dynamic range above `2^14`. (ii) "Exact 16-bit" is not exact: its `u = 2^-8` is `1/16` of E4M3's, so
`e(X) = eps^2(Q)/256` up to cell-position factors (A5, B3), not 0. (iii) "Recompute" is `d = 0` only if
the recomputed forward is bitwise identical to the first one (same kernels, same reduction order, same
SR seeds if any). Otherwise `d` is the forward rounding difference, bounded by the forward error analysis
of the stage (for a length-`m` dot product in working precision `u_w`: `|d| <= 2 gamma_m(u_w) |W||x|`), and
`e(R)` must be set to that, not to 0. (iv) Under RN `d` is a deterministic function of `x`; the
"variance" columns do not apply (B4).

---------------------------------------------------------------------------------------------------
## Part B — the additive budget theorem

### B0. Setup

Chain `h_i = f_i(h_{i-1}; theta_i)`, `i = 1..N`, `h_i in R^n`, loss `L(h_N)`. Write
`J_i(s) = d f_i/dh (s)` and `G_i(s) = d f_i/d theta_i (s)`. The forward values `h_i` are exact.
Reverse mode at stage `i` evaluates its backward map at a **stored copy** `s_i = h_{i-1} + d_i`:

    lam~_N = lam_N := grad L(h_N),      g~_i = G_i(s_i)^T lam~_i,      lam~_{i-1} = J_i(s_i)^T lam~_i,   i = N..1.

(`d_i` is the brief's `delta_{i-1}`; indexing by the stage that *uses* the copy matches the choice
`y_i` of SPEC G1.) The gradient vector is `g~ = (g~_1, ..., g~_N, lam~_0)` and `g` is its value at
`d = 0`. For weight-tied chains `g~ = (sum_i g~_i, lam~_0)`; everything below holds verbatim with the
tied operator `A_i`. `Phi_{j,i} := J_i J_{i-1} ... J_{j+1}` (exact Jacobians, `Phi_{i,i} = I`).
For a vector `mu`: `H_i[mu] := d/ds (J_i(s)^T mu)` at `s = h_{i-1}` (the `mu`-weighted Hessian of `f_i`,
symmetric) and `K_i[mu] := d/ds (G_i(s)^T mu)`; `H_i := H_i[lam_i]`, `K_i := K_i[lam_i]`.

### B1. First-order expansion [PROVED]

**Statement.** If the `f_i` are `C^2` near the `h_{i-1}`, then `g~ - g = sum_i A_i d_i + R`, where the
linear maps `A_i : R^n -> (gradient space)` have components

    (A_i d)_{stage j}  = 0                                   for j > i,
    (A_i d)_{stage i}  = K_i d,
    (A_i d)_{stage j}  = G_j^T Phi_{j,i-1}^T H_i d           for j < i,
    (A_i d)_{lam_0}    = Phi_{0,i-1}^T H_i d,

and `R = int_0^1 (1-t) D^2 g~(t d)[d, d] dt`, so `|R| <= (1/2) sup_t ||D^2 g~(t d)|| |d|^2`. The mixed
second derivative for stages `j < i` is "`A_j` with `lam_j` replaced by the first-order perturbation of
`lam_j`": with `nu := Phi_{j,i-1}^T H_i u`,

    d^2 g~ / (d d_i d d_j) [u, v]  =  ( K_j[nu] v  at stage j;   G_l^T Phi_{l,j-1}^T H_j[nu] v  at stages l < j;   Phi_{0,j-1}^T H_j[nu] v  at lam_0 ).

**Proof.** `g~` is a composition of smooth maps of `d = (d_1..d_N)`. Differentiate at `d = 0` in the
direction `d_i`: stages `j > i` are executed before stage `i` and do not see `d_i`; at stage `i` only the
evaluation point moves, giving `d g~_i = K_i d_i` and `d lam~_{i-1} = H_i d_i`; stages `j < i` are
evaluated at their unperturbed points and are linear in the incoming adjoint, so
`d lam~_{j-1} = J_j^T d lam~_j` and `d g~_j = G_j^T d lam~_j`. The remainder is Taylor's formula. The mixed
derivative: differentiate the previous display once more with respect to the evaluation point of stage
`j < i`, whose incoming adjoint perturbation is `nu`. QED

**tanh family** (`f_i(h) = h + W_i tanh(h)` or `W_i tanh(h)`, `phi = tanh`, parameters `W_i`):
`J_i^T lam = lam + phi'(h) * (W_i^T lam)` (resp. without the first term), `G_i^T lam = lam phi(h)^T`
(an outer product), hence `H_i = diag(c_i)`, `c_i := phi''(h_{i-1}) * (W_i^T lam_i)`, and

    (A_i d)_{W_i} = lam_i (phi'(h_{i-1}) * d)^T,    (A_i d)_{W_j} = (Phi_{j,i-1}^T (c_i * d)) phi(h_{j-1})^T  (j < i),    (A_i d)_{lam_0} = Phi_{0,i-1}^T (c_i * d).

Column norms (what the budget needs), with the Gramian recurrence `S_0 = I` (or 0 if `lam_0` is not
counted), `S_j = J_j S_{j-1} J_j^T + |phi(h_{j-1})|^2 I`:

    q_ik := |A_i e_k|^2 = |lam_i|^2 phi'(h_{i-1,k})^2 + c_ik^2 (S_{i-1})_kk .          (cost O(N n^3) for all i, k)

**Bilinear / quadratic family** (`f_i(h; W_i) = W_i h + gamma (U_i h) * (V_i h)`, `U_i, V_i` frozen;
`gamma = 0` is the linear layer `W_i h`, bilinear in `(W_i, h)`):
`J_i(s)^T lam = W_i^T lam + gamma [U_i^T(lam * V_i s) + V_i^T(lam * U_i s)]` and `G_i(s)^T lam = lam s^T` are
**linear in the stored copy `s`**; `H_i[mu] = gamma (U_i^T diag(mu) V_i + V_i^T diag(mu) U_i)`, `K_i[mu] d = mu d^T`.

verified by `g1_precision_ref.scale_test` (`exp_b_final.py` B5a): with `d` = one SR draw of the storage
errors scaled by `s = 2^0..2^-8`, the remainder `|g~(s d) - g - s A d|` has log-log slope 1.995 to 2.003 in
all 10 chain/assignment cases (tanh_res, tanh_mlp, quad; N in {6,12}, n in {32,64}; all-E4M3 and
mixed), and `|rem| / (s^2 |A d|)` is constant to 3 digits (e.g. tanh_res N=12 n=64 all-Q:
0.0663, 0.0683, 0.0685, 0.0685 at s = 1, 1/4, 1/16, 1/64); at full E4M3 scale the remainder is 0.8% to
6.6% of the first-order term, at (1,8,7) scale 0.1% to 0.4%. Closed-form column norms vs propagated
ones (`colsq_tanh_closed_form` vs `colsq`): max relative difference 8.3e-16. Exact gradient vs central
finite differences: relative error 1.5e-10 to 9e-9.

### B2. Multi-affine structure of backward-affine stages [PROVED]

**Definition.** Stage `i` is *backward-affine* if `s -> (J_i(s)^T lam, G_i(s)^T lam)` is affine for every
`lam`. Equivalently `f_i` is at most quadratic in `h` and `d f_i/d theta_i` is affine in `h`. Members:
linear, convolution and matmul layers `W h + b`; the quadratic family of B1.

**Statement.** If all stages are backward-affine, `g~` is **multi-affine** in `(d_1, ..., d_N)`: affine
in each `d_i` separately. Hence there is a finite exact expansion

    g~ - g = sum over nonempty S of {1..N} of M_S[d_S],     M_{{i}} = A_i,

with `M_S` linear in each `d_i`, `i in S` (no power of any single `d_i` above one; `M_{{j,i}}` is the mixed
derivative of B1). In particular, when only one stage is perturbed the first-order formula is exact
for perturbations of any size. If the `d_i` are independent across stages with zero mean, then

    E[g~] = g exactly,     E|g~ - g|^2 = sum_S E|M_S[d_S]|^2  >=  sum_i E|A_i d_i|^2 = sum_i eps_i^2,

and the excess is `O(gap^4)` (pair terms `E|M_{ji}[d_j, d_i]|^2 = sum_{k,l} sigma_jk^2 sigma_il^2 |M_{ji}[e_k, e_l]|^2`).

**Proof.** `lam~_{i-1} = J_i(h_{i-1} + d_i)^T lam~_i` is affine in `d_i` for fixed `lam~_i`, linear in
`lam~_i`, and `lam~_i` depends only on `d_{i+1}, ..., d_N`. By downward induction `lam~_j` is multi-affine in
`(d_{j+1..N})`, and `g~_j = G_j(h_{j-1} + d_j)^T lam~_j` is multi-affine in `(d_{j..N})`. A multi-affine
function is the sum of its multilinear parts `M_S`. Moments: for `S != S'` pick a stage in exactly one of
them; it enters `<M_S, M_{S'}>` linearly, is independent of everything else and has mean zero, so
`E<M_S, M_{S'}> = 0`; likewise `E M_S = 0`. QED

Remark (proved, not machine-tested): a ReLU layer whose sign mask is stored exactly (1 bit per element)
is backward-affine in the stored magnitude, so it belongs here.

verified by `exp_b_final.py` B5a2 (quad, N = 6, n = 32): affinity defect
`|D(s d_i) - s D(d_i)| / |s D(d_i)|` <= 9.1e-13 for O(1) perturbations scaled by s in {1e-3, 7, 1e3} at
every stage; single-stage first-order formula exact to 1.1e-15; pair interaction
`D(d_i + d_j) - D(d_i) - D(d_j)` is bilinear to 3e-15 to 5e-15 while being 9% to 15% of `|g|`; the same
affinity test on the tanh chain fails with defect 0.28 (control). Exact unbiasedness, 200,000 draws:
noise-debiased `|mean error|^2` = -0.35 and -0.33 times the Monte-Carlo noise floor (all-Q, mixed), i.e.
zero; variance ratio 1.00029 +- 0.00038 and 0.99961 +- 0.00059. The predicted positive excess is too
small to resolve unpaired; paired (B7 definition) it is +9.0e-4 +- 2.3e-4 against `E|R|^2/E|F|^2` = 8.6e-4
(N = 12, n = 64, all-Q).

### B3. Additive variance theorem (stochastic rounding) [PROVED]

**Hypotheses.** (H1) forward values exact; `f_i in C^3` on a neighbourhood of the segments
`[h_{i-1}, s_i]`. (H2) the storage errors `d_ik` (stage `i`, element `k`) are independent over all
`(i,k)`, `E d_ik = 0`, `Var d_ik = sigma_ik^2`, `|d_ik| <= h_ik`. SR with independent draws per stage and
per element satisfies (H2) with `sigma_ik^2 = h_ik^2 p_ik (1 - p_ik)` (A1); the draws of different passes
of a tied/periodic stage must be independent too.

**Statement.** Let `F := sum_i A_i d_i` and `q_ik := |A_i e_k|^2`. Then

    (a)  E[F] = 0   and   E|F|^2 = sum_i eps_i^2,    eps_i^2 := E|A_i d_i|^2 = sum_k q_ik sigma_ik^2 = tr(A_i Sigma_i A_i^T)      (exact);
    (b)  E[g~] - g = sum_i b_i + O(gap^3),    b_i := (1/2) sum_k sigma_ik^2 B_ik,    B_ik := d^2 g~ / d d_ik^2 at d = 0;
    (c)  E|g~ - g|^2 = sum_i eps_i^2 + tau + |sum_i b_i|^2 + V_2 + O(gap^5),
         tau := sum_{i,k} E[d_ik^3] <A_i e_k, B_ik> = O(gap^3),      V_2 := Var(Q) + 2 E<F, C> = O(gap^4),

where `Q = (1/2) D^2 g~(0)[d,d]` and `C` is the cubic Taylor remainder. So **to first order the squared
errors of the stages add, and nothing else does**: `Var[g~ - g] = sum_i eps_i^2 (1 + O(gap))`.

**Proof.** (a) `E<A_i d_i, A_j d_j> = sum_{k,l} <A_i e_k, A_j e_l> E[d_ik d_jl]`, and `E[d_ik d_jl] = 0`
unless `(i,k) = (j,l)` by independence and zero mean. (b) Taylor: `g~ - g = F + Q + C`. `E F = 0`.
`E Q = (1/2) sum_{a,b} (d^2 g~/d d_a d d_b) E[d_a d_b] = (1/2) sum_a sigma_a^2 B_a`. `E C` involves third
moments, `O(gap^3)`. (c) `E|F+Q+C|^2 = E|F|^2 + 2E<F,Q> + E|Q|^2 + 2E<F,C> + O(gap^5)`.
`2E<F,Q> = sum_{a,b,c} <A e_a, d^2 g~/d d_b d d_c> E[d_a d_b d_c]` and `E[d_a d_b d_c] != 0` only for
`a = b = c`, which gives `tau`. `E|Q|^2 = |E Q|^2 + Var(Q)`. QED

For the tanh family `B_ik` is obtained from the same sweep as `A_i e_k` with `phi' -> phi''` in the
weight-gradient seed and `phi'' -> phi'''` in the adjoint seed (`g1_precision_ref.bias2`,
`skew_correction`).

**Explicit `eps_i^2`** (per stage, `x = h_{i-1}`, format gap `h_k = 2^-t 2^floor(log2|x_k|)`, after the
per-tensor scale for E4M3):

    exact (conditional on the activation):   eps_i^2 = sum_k q_ik h_k^2 p_k (1 - p_k)
    p uniform in the cell:                   eps_i^2 = (1/6) sum_k q_ik h_k^2
    Benford significand:                     eps_i^2 = c_SR(t) sum_k q_ik x_k^2,   c_SR = 5.503e-6 ((1,8,7)),  1.406e-3 (E4M3)     (A5)
    rigorous upper bound:                    eps_i^2 <= (1/4) sum_k q_ik h_k^2 <= u^2 sum_k q_ik x_k^2 <= u^2 |x|_inf^2 |A_i|_F^2
    Frobenius shortcut (only if q_ik and x_k^2 are uncorrelated over k):   eps_i^2 ~ c_SR(t) |A_i|_F^2 rms(x)^2,   |A_i|_F^2 = sum_k q_ik

`eps_i^2(E4M3) / eps_i^2((1,8,7)) = 2^8` up to the cell-position factors.

verified by `g1_precision_ref.mc`, `mc_paired`, `eps2` (`exp_b_final.py` B5b, B5b2, B6k), see B7.
Headline: the linearised identity (a), tested without any linearisation error by evaluating `F` on the
same draws: `mean|F|^2 / sum eps_i^2` has z-scores with mean -0.04, rms 0.90, max |z| 2.90 over 206
chain/format/kappa configurations (2,000 to 4,000 draws each).

### B4. Round-to-nearest: only a worst-case bound, and errors can be coherent [PROVED]

**Statement.** Under RN, `d_i` is a deterministic function of `h_{i-1}` with `|d_ik| <= h_ik / 2`, and
to first order

    |g~ - g|  <=  sum_i |A_i d_i|  <=  sum_i eps_i^RN,      eps_i^RN := (1/2) sum_k |A_i e_k| h_ik   ( <= (1/2) ||A_i||_2 |h_i|_2-type bounds also hold ).

The stage errors add **linearly**: `(sum_i eps_i)^2`, not `sum_i eps_i^2`. Moreover

    ( sum_i eps_i^RN )^2  <=  N n * sum_{i,k} q_ik h_ik^2 / 4,

with equality iff all `|A_i e_k| h_ik` are equal; the right-hand sum is the SR budget at `p = 1/2`. So the
RN error can exceed the SR prediction `sqrt(sum eps_i^2)` by a factor up to `sqrt(N n)`, and that factor
is attained (B5 example). The RN "noise model" `eps_i^2 = sum_k q_ik h_k^2/12` is an assumption about the
activations, not a theorem.

**Proof.** Triangle inequality over stages and over elements; then Cauchy-Schwarz over the `N n` terms. QED

Consequence for PC-MCK: with RN storage the precision constraint must be
`sum_i eps_i^RN(y_i) <= sqrt(E_max)`. It is still additive over stages, so the DP is unchanged; only the
per-stage numbers and the right-hand side change.

### B5. Numerical verification (binary64 reference; `exp_b_final.py`)

Chains: `tanh_res` (`h + W tanh h`, `W` Gaussian, std `1/sqrt(n)`), `tanh_mlp` (`W tanh h`, gain 1.5),
`quad` (`W h + 0.25 (Uh)*(Vh)`), quadratic loss, gradient = all `W_i` gradients and `lam_0`.
Assignments are strings over R (exact), Q (E4M3, SR), X ((1,8,7), SR via `float_formats.sr_1_8_7`).

**(a) first-order formula** — see B1 (slopes 1.995 to 2.003).

**(b) Monte-Carlo variance vs `sum_i eps_i^2`.** `ratio = mean_m |g~_m - g|^2 / sum_i eps_i^2`, standard
error from the sample standard deviation of the squared norms. `nl` is the paired excess
`mean(|D|^2 - |F|^2)/mean|F|^2` (same draws; isolates the nonlinear remainder; 4,000 draws) and `tau` the
analytic third-moment correction `tau / sum eps^2`.

| chain | assignment | ratio, 2,000 draws | ratio, 20,000 draws | paired nl | tau (analytic) | rel. error sqrt(sum eps^2)/|g| |
|---|---|---|---|---|---|---|
| tanh_res N=6 n=32 | QQQQQQ | 1.0101 +- 0.0053 | 1.0128 +- 0.0017 | +0.0143 +- 0.0005 | +0.0096 | 2.7e-2 |
| | XXXXXX | 1.0019 +- 0.0051 | 0.9962 +- 0.0017 | -0.00057 +- 0.00003 | -0.00062 | 1.7e-3 |
| | QXRQXR | 1.0079 +- 0.0059 | 1.0078 +- 0.0019 | +0.0044 +- 0.0007 | -0.0002 | 1.5e-2 |
| | RXXQRX | 0.9978 +- 0.0118 | 1.0091 +- 0.0039 | +0.0089 +- 0.0017 | -0.0036 | 8.9e-3 |
| | RQQQRX | 1.0054 +- 0.0066 | 1.0083 +- 0.0021 | +0.0101 +- 0.0007 | +0.0044 | 1.8e-2 |
| tanh_res N=12 n=64 | Q x 12 | 0.9975 +- 0.0046 | 1.0009 +- 0.0014 | +0.0002 +- 0.0003 | -0.0045 | 3.4e-2 |
| | X x 12 | 1.0047 +- 0.0047 | 0.9994 +- 0.0014 | +0.00004 +- 0.00002 | +0.00004 | 2.1e-3 |
| | (QXR) x 4 | 0.9941 +- 0.0053 | 1.0001 +- 0.0017 | -0.0019 +- 0.0003 | -0.0044 | 2.0e-2 |
| | RXXQRXQQQRQX | 0.9979 +- 0.0060 | 1.0012 +- 0.0019 | +0.0007 +- 0.0004 | -0.0037 | 2.3e-2 |
| | RQQQRXRXRRRQ | 0.9923 +- 0.0046 | 0.9988 +- 0.0014 | -0.0005 +- 0.0003 | -0.0036 | 2.1e-2 |
| tanh_mlp N=12 n=64 | Q x 12 | 1.0000 +- 0.0071 | 0.9947 +- 0.0022 | -0.0004 +- 0.0005 | -0.0048 | 7.4e-2 |
| | X x 12 | 1.0142 +- 0.0076 | 0.9995 +- 0.0023 | -0.00005 +- 0.00003 | -0.00012 | 4.6e-3 |
| | (QXR) x 4 | 0.9948 +- 0.0075 | 0.9965 +- 0.0023 | -0.0043 +- 0.0004 | -0.0051 | 3.9e-2 |
| | RXXQRXQQQRQX | 0.9900 +- 0.0070 | 0.9936 +- 0.0022 | -0.0033 +- 0.0005 | -0.0054 | 5.3e-2 |
| | RQQQRXRXRRRQ | 1.0107 +- 0.0083 | 0.9977 +- 0.0025 | -0.0047 +- 0.0006 | -0.0071 | 3.9e-2 |
| quad N=6 n=32 | QQQQQQ | 0.9958 +- 0.0037 | 1.0022 +- 0.0012 | +0.00017 +- 0.00014 | 0 | 4.2e-2 |
| | XXXXXX | 0.9990 +- 0.0043 | 1.0008 +- 0.0014 | +0.00002 +- 0.00001 | 0 | 2.6e-3 |
| | QXRQXR | 0.9958 +- 0.0058 | 1.0011 +- 0.0019 | +0.00011 +- 0.00008 | 0 | 2.7e-2 |
| | RXXQRX | 0.9983 +- 0.0072 | 1.0023 +- 0.0023 | -0.00000 +- 0.00001 | 0 | 2.0e-2 |
| | RQQQRX | 0.9969 +- 0.0046 | 0.9989 +- 0.0015 | +0.00015 +- 0.00009 | 0 | 3.3e-2 |
| quad N=12 n=64 | Q x 12 | 1.0021 +- 0.0032 | 1.0024 +- 0.0010 | +0.00090 +- 0.00023 | 0 | 4.8e-2 |
| | X x 12 | 0.9977 +- 0.0030 | 1.0014 +- 0.0010 | -0.00000 +- 0.00001 | 0 | 3.2e-3 |
| | (QXR) x 4 | 1.0035 +- 0.0037 | 0.9996 +- 0.0012 | +0.00028 +- 0.00011 | 0 | 2.8e-2 |
| | RXXQRXQQQRQX | 0.9976 +- 0.0044 | 0.9993 +- 0.0014 | +0.00045 +- 0.00013 | 0 | 3.1e-2 |
| | RQQQRXRXRRRQ | 1.0088 +- 0.0047 | 1.0005 +- 0.0014 | +0.00010 +- 0.00013 | 0 | 2.9e-2 |

Reading: at 2,000 draws all 25 ratios are within 1.9 sigma of 1 (rms z = 1.05): the resolution of a
2,000-draw test (about 0.5%) cannot see the second-order terms. At 20,000 draws four small-chain E4M3
rows are significantly above 1 (z = 7.5, 4.2, 2.3, 4.0): that is the real remainder, confirmed by the
paired column. For (1,8,7) the paired excess equals the analytic `tau` to the last digit shown
(-0.00057 vs -0.00062, +0.00004 vs +0.00004, -0.00005 vs -0.00012 +- 0.00003), i.e. the expansion (c) is
verified through third order; for E4M3 `tau` has the right size but the `O(gap^4)` terms (0.2% to 0.7%)
are visible too.

**Additivity across stages, directly** (tanh_res N=12 n=64, assignment (QXR)x4, 20,000 draws each):
storing one stage at a time gives `mse_i / eps_i^2` = 0.9887 +- 0.0011, 1.0003 +- 0.0011, 0.9976 +- 0.0018,
0.9999 +- 0.0026, 1.0012 +- 0.0043, 1.0055 +- 0.0029, 1.0165 +- 0.0040, 1.0025 +- 0.0028 (stages 1, 2, 4, 5,
7, 8, 10, 11); storing all eight at once gives `mse_mixed / sum_i mse_i` = 1.0004 +- 0.0022. Per-stage
`eps_i^2(Q)/eps_i^2(X)` on this chain: 187 to 320 (twelve stages; nominal 256).

**Second-order bias** (100,000 draws): tanh_res N=12 n=64 all-Q: noise-debiased `|mean error|^2` = 2.707
(noise floor 0.022) vs analytic `|sum_i b_i|^2` = 2.822, cosine between measured and analytic bias vectors
0.9965; `|bias|/|g|` = 1.19e-3, `|bias|` = 3.6% of the rms error. tanh_mlp all-Q: 0.2361 vs 0.2405, cosine
0.9944. All-X: predicted `|bias|/|g|` = 4.6e-6 and 6.7e-6, below the Monte-Carlo floor (not resolved).

**Simplified predictors** (`eps2(model=...)` relative to the exact conditional formula, same 25 rows):
`h^2/6` model 0.93 to 1.36 (median about 1.03; the outliers are short chains where a few elements
dominate); Benford constant `c_SR x^2` 0.90 to 1.37; **Frobenius shortcut 4.3 to 6.6 for tanh_res**,
1.3 to 1.5 for tanh_mlp, 0.89 to 1.09 for quad. The shortcut overestimates for saturating nonlinearities
because sensitivity `q_ik` and magnitude `x_k^2` are anti-correlated (large `|h_k|` means small `phi'`);
by Chebyshev's sum inequality it is then an upper bound. Use `sum_k q_ik sigma_ik^2`, not `|A_i|_F^2`.

**(c) RN coherence — the cautionary counterexample** (`coherent_rn_conv_example`; kill file P1).
Periodic 3-tap convolution `w = (1/4, 1/2, 1/4)` shared by all `N` stages, steady state `h_i = c0 * 1`,
`L = mean(h_N)`, gradient with respect to the three taps. The stage backward is linear in the stored
copy, so `g~ - g = sum_i A_i d_i` exactly and `(A_i d)_t = (1/n) sum_k d_k`.

| N, n | c0 | format | RN `|g~ - g|` | `sqrt(sum eps_i^2)` (SR) | factor | `sqrt(N n) |d|/sigma` | SR check: MC ratio |
|---|---|---|---|---|---|---|---|
| 12, 64 | 1 + 2^-8 | (1,8,7) | 0.0811899 | 0.00292969 | **27.713** | 27.713 | 0.996 +- 0.010 |
| 12, 64 | 0.3 | (1,8,7) | 0.0162380 | 0.000717624 | 22.627 | 22.627 | 1.002 +- 0.010 |
| 12, 64 | 1 + 2^-4 | E4M3 | 1.29904 | 0.046875 | 27.713 | 27.713 | 0.999 +- 0.010 |
| 12, 64 | 0.3 | E4M3 | 0.259808 | 0.0114820 | 22.627 | 22.627 | 1.001 +- 0.010 |
| 6, 32 | 1 + 2^-8 | (1,8,7) | 0.0405949 | 0.00292969 | 13.856 | 13.856 | 1.003 +- 0.010 |
| 1024, 64 | 1 + 2^-8 | (1,8,7) | 6.92820 | 0.0270633 | 256.0 | 256.0 | — |
| 32768, 64 | 1 + 2^-8 | (1,8,7) | 221.703 | 0.153093 | 1448.2 | 1448.2 | — |

A less contrived instance (`fixed_point_chain`: weight-tied `h + W tanh h + b` at an exact fixed point,
`W = G/N`, generic activations, full tied weight gradient and `lam_0`, n = 32): RN error /
`sqrt(sum eps_i^2)` = 1.78, 2.53, 5.07, 10.16 for (1,8,7) and 1.84, 2.60, 5.22, 10.44 for E4M3 at
N = 6, 12, 48, 192; this follows `sqrt(N/2)` (1.73, 2.45, 4.90, 9.80), the stage-coherent factor with
uniformly distributed cell positions. Against the RN noise model the factor is 2.7, 3.8, 7.7, 15.4.

Honest counterpart: on the five *generic random* chains RN behaves like noise:
`|g~-g|^2 / sum_i sum_k q_ik h_k^2/12` = 0.79 to 1.58 (ten cases, one realisation each) and RN is below the SR
budget (`|g~-g|^2 / sum eps_i^2(SR)` = 0.42 to 0.80). RN is usually better than SR by the factor 2 of A5
and has no guarantee.

### B6. Condition-number sweep and validity domain [MEASURED, with the mechanism PROVED in B3(c)]

Sweep (`exp_b_final.py` B6k): `N = 12`, `n = 32`, `W_i = P diag(sigma) Q^T` with Haar `P, Q` and singular
values geometric between `sigma_max` and `sigma_max/kappa` (`cond_2(W_i) = kappa` exactly),
`kappa in {1, 1e2, 1e4, 1e6, 1e8}`, two seeds, assignments all-Q, all-X, (QXR)x4, paired Monte-Carlo with
4,000 and 2,000 draws. Measured median stage-Jacobian condition numbers for `tanh_mlp`: 22, 5e2, 8e4,
1e7, 7e8. Two normalisations:

*Frobenius* (`||W||_F^2 = g^2 n`, activations stay O(1), `|h|_inf <= 9.3`), families tanh_mlp, tanh_res,
tanh_mlp with graded rows `diag(sigma) Q` (activation dynamic range `kappa`), tanh_mlp counting only `lam_0`,
and quad:

| max over configs of paired `|nl|` | kappa=1 | 1e2 | 1e4 | 1e6 | 1e8 |
|---|---|---|---|---|---|
| tanh families, assignment contains E4M3 (16 configs per column) | 0.020 | 0.025 | 0.048 | 0.036 | 0.034 |
| tanh families, all (1,8,7) (8 per column) | 0.0012 | 0.0012 | 0.0020 | 0.0030 | 0.0015 |
| quad, contains E4M3 (4 per column) | 0.0000 | 0.0002 | 0.0004 | 0.0003 | 0.0001 |

There is **no trend in kappa**: the first-order additive law is accurate to 5% (E4M3; median 0.8%) and
0.3% ((1,8,7); median 0.06%) for all `kappa <= 1e8`, and the linearised identity B3(a) holds throughout
(z-scores above). The plain 2,000-draw ratio becomes noisier at large kappa because the squared error
is heavy-tailed (coefficient of variation up to 2): e.g. tanh_res, geo, kappa = 1e6, all-X gave
0.844 +- 0.058 at 1,000 draws and 0.983 +- 0.004 at 200,000 draws (analytic expectation 1 - 0.012).

*Geometric mean* (`sigma in [kappa^-1/2, kappa^1/2]`, so `|h|_inf` grows like `kappa^1/2`): paired `nl`,
seed 11 / seed 12:

| family | format | kappa=1 | 1e2 | 1e4 | 1e6 | 1e8 |
|---|---|---|---|---|---|---|
| tanh_mlp | all E4M3 | -0.003 / -0.004 | +0.019 / -0.018 | -0.017 / **-0.22** | **-0.17 / -0.78** | grad = 0 / **+1.40** |
| tanh_mlp | all (1,8,7) | 0.000 / 0.000 | 0.000 / -0.001 | +0.004 / -0.018 | -0.007 / +0.015 | grad = 0 / +0.008 |
| tanh_res | all E4M3 | +0.004 / +0.008 | +0.020 / -0.006 | -0.031 / **+0.12** | +0.037 / +0.019 | **+0.14** / -0.082 |
| tanh_res | all (1,8,7) | 0.000 / 0.000 | 0.000 / +0.004 | +0.003 / 0.000 | -0.012 / +0.009 | -0.020 / +0.001 |
| `|h|_inf` | | 3 to 7 | 8 to 27 | 83 to 180 | 830 to 1900 | 6e3 to 2e4 |

(standard errors 0.001 to 0.03, largest for the bold entries; "grad = 0": every unit saturated, the
exact gradient and the prediction are both 0.) Here the first-order law **stops being accurate for E4M3
at kappa about 1e4** (errors above 10%, `|h|_inf` about 100), and is useless at 1e6 to 1e8, while for
(1,8,7) it stays within 2% up to kappa = 1e8. The cause is the activation scale, not the conditioning:
a gain sweep without any ill-conditioning (`tanh_res`, Gaussian `W`, gain 0.5 to 16, B6g) gives E4M3
`nl` = -0.006, +0.001, +0.007, +0.011, +0.052, +0.048 (+- 0.0002 to 0.004) at `|h|_inf` = 2.5, 5.5, 11, 28,
61, 123, and (1,8,7) `|nl| <= 0.003`.

**Validity domain (to be stated with T5).**
* (V1) *gap versus curvature.* `theta := max_{i,k} h_ik |phi''(h_k)/phi'(h_k)|` (the relative change of the
  local slope across one grid gap; for tanh `theta = max 2|tanh h_k| h_ik <= 2^(1-t)|h|_inf`). The relative
  error of the additive law is `O(theta)` through `tau` and `O(theta^2)` through `V_2`. `theta << 1` means
  `|h|_inf << 4` for E4M3 and `<< 64` for (1,8,7). `theta` is pessimistic (saturated units carry no
  weight): measured errors are still below 5% at `theta = 1..2` and reach 10% to 100% only for
  `theta >= 16`. The computable indicator is `|tau| / sum eps_i^2` (`skew_correction`), which tracks the
  measured error (e.g. -0.0231 predicted vs -0.0211 +- 0.0012 measured; -0.224 vs -0.170 at breakdown).
* (V2) *chain length.* `|sum_i b_i|^2` and the pair part of `V_2` can grow like `N^2 gap^4` while
  `sum_i eps_i^2` grows like `N gap^2`; the relative error is then `N / N*` with
  `N* ~ (eps_i / |b_i|)^2 ~ 1 / (c_SR x curvature^2)`. Measured (`exp_b_final.py` B6b, tied fixed-point
  chain, n = 16, 4,000 draws; "corrected" = `1 + (|sum b_i|^2 + tau)/sum eps_i^2`, all analytic):

  | N | E4M3 measured | E4M3 corrected | E4M3 `|sum b|^2/sum eps^2` | (1,8,7) measured | (1,8,7) `|sum b|^2/sum eps^2` |
  |---|---|---|---|---|---|
  | 12 | 1.014 +- 0.006 | 1.001 | 0.0132 | 0.998 +- 0.006 | 6e-5 |
  | 48 | 1.045 +- 0.006 | 1.042 | 0.0537 | 0.998 +- 0.006 | 2.4e-4 |
  | 192 | 1.205 +- 0.007 | 1.204 | 0.2158 | 0.999 +- 0.006 | 9.6e-4 |
  | 768 | 1.870 +- 0.011 | 1.853 | 0.8641 | 0.999 +- 0.006 | 3.8e-3 |

  so `N* ~ 890` stages for E4M3 and `~ 2.0e5` for (1,8,7) on this chain (ratio 225, nominal 2^8).
  Extrapolated by the verified formula to the SPEC sizes: E4M3 at N = 32768 has mean-square error about
  38 times the variance budget; (1,8,7) about 1.16 times. On untied random chains the bias adds
  incoherently and no growth is seen: ratio 1.023, 1.001, 1.005, 1.008 (+- 0.007 to 0.009) at
  N = 12, 48, 192, 768 with `|sum b|^2 / sum eps^2` constant at 0.0013 to 0.0016.
* (V3) *range.* E4M3 needs the per-tensor scale; without it values outside `[2^-9, 448]` saturate or
  flush and SR is biased (A0). (1,8,7) inputs must be binary32-representable for exact unbiasedness (A2).
* (V4) *what the budget measures.* `sum_i eps_i^2` controls the total 2-norm of the gradient error. It
  does not control the relative error of a small sub-vector (for instance `lam_0` when the Jacobian product
  is strongly contracting); the worst-case second-order bound carries a factor
  `cond(J_j) ||J_j(s_j) - J_j(h_{j-1})|| / ||J_j||` for such components. None of the random families
  above exhibits this (the `lam_0`-only row of the sweep stays within 3.4%).

### B7. Recommended form of T5

Let `sigma_ik^2 = h_ik^2 p_ik(1-p_ik)`, `q_ik = |A_i e_k|^2`, `eps_i^2 = sum_k q_ik sigma_ik^2`,
`beta_i := |b_i|` with `b_i = (1/2) sum_k sigma_ik^2 B_ik`.

* SR, exact statement: `E|F|^2 = sum_i eps_i^2` and `E|g~ - g|^2 <= sum_i eps_i^2 + (sum_i beta_i)^2 + tau + V_2`.
  A budget that is safe for long tied chains is `sum_i eps_i^2 + (sum_i beta_i)^2 <= E_max`: two additive
  accumulators. For backward-affine stages `beta_i = 0`, `tau = 0`, the gradient is exactly unbiased and
  `sum_i eps_i^2` is a lower bound on the variance with `O(gap^4)` excess.
* RN: `|g~ - g| <= sum_i eps_i^RN` (first order), `eps_i^RN = (1/2) sum_k |A_i e_k| h_ik`.
* `e_i(X) = eps_i^2((1,8,7)) ~ eps_i^2(E4M3)/256`, not 0.
* Per-stage numbers are class-dependent only through `q_ik` and the activation statistics; `q_ik`
  depends on the position in the chain (upstream Gramian `S_{i-1}`), so SPEC hypothesis H1 ("stages of
  one class share e") is an approximation for the precision term.

### B8. Prior art, and when the additive model is an expectation, a lower bound or an upper bound

**Prior art.** ActNN (Chen, Zheng, Yao, Wang, Stoica, Mahoney, Gonzalez, arXiv:2104.14129; read in full,
see `notes/coord-4/literature/prior_art_G.md`) proves (Theorem 1) that with an unbiased quantiser of the
saved context the activation-compressed gradient is unbiased, and (Theorem 3) that the gradient variance
is the full-precision variance plus a sum over layers of expected conditional variances, each layer's
term conditioned on the already noisy incoming gradient. B3(a) is the first-order form of Theorem 3: the
noisy incoming cotangent `lam~_i` is replaced by the exact `lam_i`, which makes `eps_i^2` a constant per
stage and choice (what PC-MCK needs), at a relative cost `O(gap)` quantified by B3(c). Theorem 1 is exact
only for backward-affine stages (B2); for curved stages the bias is second order (B3(b)). What this note
adds to ActNN: the explicit operator `A_i` and `eps_i^2 = sum_k q_ik sigma_ik^2`; the second-order bias and
skew terms; the non-asymptotic bound B8.1; the RN coherence counterexample; the per-format constants.

**Cotangent reading of B1.** The forward values, hence the loss value, are exact; only the reverse sweep
sees the stored copy. The error `d_i` enters only through the evaluation point of stage `i`'s VJP and, to
first order, injects the cotangent perturbation `H_i[lam_i] d_i` (the `lam_i`-weighted Hessian of `f_i`
applied to `d_i`) and the parameter-gradient perturbation `K_i[lam_i] d_i`, which then travel through the
exact linear reverse sweep of stages `i-1, ..., 1`. So `A_i = (exact reverse sweep from stage i-1) o (K_i, H_i)`
and `g~ - g = sum_i A_i d_i + R`, which is a sum over stages: that is the whole reason the budget is additive.

**Status of each form** (`F = sum_i A_i d_i`; `M_2 := sup ||D^2 g~(d)||` over the box `|d_ik| <= h_ik`,
operator norm of the bilinear map; `eta_i := sum_k h_ik^2 <= 4u^2 |x_i|^2` in the normal range):

| statement | rounding | kind | where |
|---|---|---|---|
| `E|F|^2 = sum_i eps_i^2` | SR, independent draws (H2) | **equality in expectation** (exact) | B3(a) |
| `E|g~ - g|^2 = sum_i eps_i^2 (1 + O(gap))` | SR, `C^3` stages | expectation, first order; the `O(gap)` term `tau` has either sign, so **neither bound** | B3(c) |
| `E|g~ - g|^2 >= sum_i eps_i^2`, excess `O(gap^4)`, `E g~ = g` | SR, backward-affine stages | **lower bound** | B2 |
| `(E|g~ - g|^2)^(1/2) <= (sum_i eps_i^2)^(1/2) + (M_2/2) sum_i eta_i` | SR | **rigorous upper bound** | B8.1 |
| `|g~ - g| <= sum_i eps_i^RN + (M_2/8) sum_i eta_i` | RN | **sure upper bound**, linear in the stages | B4, B8.1 |
| `sum_i eps_i^2` as a bound on `|g~ - g|^2` | RN | **false** (factor `sqrt(N n)` attained) | B4, B5(c) |
| `P(|F| >= r) <= sum_i eps_i^2 / r^2` | SR | tail bound (Chebyshev) | B8.2 |

**B8.1 Non-asymptotic remainder bound [PROVED].** The box `D = {d : |d_ik| <= h_ik}` is convex and
contains `0`, so Taylor's formula with integral remainder along `[0, d]` gives
`|R(d)| <= (1/2) M_2 |d|^2 <= (1/2) M_2 sum_{i,k} h_ik^2` for every `d` in `D`, surely. Under SR, Minkowski's
inequality in `L^2` gives
`(E|g~ - g|^2)^(1/2) <= (E|F|^2)^(1/2) + (E|R|^2)^(1/2) <= (sum_i eps_i^2)^(1/2) + (M_2/2) sum_i eta_i`
and the matching lower bound with a minus sign. Under RN `|d_ik| <= h_ik/2`, so `|R| <= (M_2/8) sum_i eta_i`
and `|g~ - g| <= sum_i |A_i d_i| + |R| <= sum_i eps_i^RN + (M_2/8) sum_i eta_i`. QED
Consequence for PC-MCK: `eta_i(y)` is itself additive over stages (`eta(R) = 0`, `eta(X) = eta(Q)/256` up to
cell factors), so the **sufficient** SR constraint `(sum_i e_i(y_i))^(1/2) + (M_2/2) sum_i eta_i(y_i) <= E_max^(1/2)`
is a DP with two additive accumulators, exactly as cheap as the original up to the second budget
dimension. It reduces to the first-order constraint when `M_2 sum eta_i << (sum eps_i^2)^(1/2)`, i.e. when the
relative correction, of order `M_2 u |x| / |A|`, is small; B6 measures where it is not. `M_2` must be
bounded separately (for the quadratic family `M_2` involves only the mixed second derivatives of B1;
for tanh, `|phi''| <= 0.77` and `|phi'''| <= 2` bound it in terms of the weights).

**B8.2 [PROVED].** Chebyshev's inequality applied to B3(a): `P(|F| >= r) <= E|F|^2 / r^2`. A sharper
sub-Gaussian tail holds for sums of independent bounded mean-zero vectors in a Hilbert space (Pinelis,
Ann. Probab. 22 (1994), Thm 3.5), with variance proxy `sum_{i,k} q_ik h_ik^2` (`|A_i e_k d_ik| <= |A_i e_k| h_ik`);
this is cited, not re-derived or tested here.

### B9. Check functions for the coordinator's pytest (all < 5 s together)

`verify/g1_precision_checks.py` (new; imports the two reference modules, edits nothing; each function
raises `AssertionError` on failure and returns its numbers; times on this machine):

| function | statements checked | time |
|---|---|---|
| `check_unit_roundoffs()` | A0, A4, A7: `u = 2^-8` (X), `2^-4` (Q); RN sup `u/(1+u)` attained at `1+u`; SR sup `2u` | < 0.01 s |
| `check_storage_formats(n_mc=100_000)` | A0-A5 (wraps `g_storage_formats.selfcheck`): E4M3 grid, `sr_1_8_7` exactly unbiased on binary32 inputs and biased by `fl32(x) - x` on binary64 inputs, MSRE closed forms | 0.07 s |
| `check_precision_budget(M=2000)` | B1 slope 2, B2 multi-affinity, B3 MC ratio, `eps^2(Q)/eps^2(X)` in (64, 1024), B4/B5 coherent RN factor `sqrt(N n)` (wraps `g1_precision_ref.selfcheck`) | 0.03 s |
| `check_bfd_sharp_instances(pmax=12)` | C3(b) for all 66 pairs `s < p <= 12`; equals kill G2-K5 at `(24, 8)` | 0.01 s |
| `check_bfd_binary32_horizon()` | C3 at `(24, 8)` in real `numpy.float32`: identical for 65794 items, diverges at 65795 | 0.05 s |
| `check_bfd_horizon_toy(p, s, B, Ehi)` | C3(a) + invariants (I), (J2), exhaustive memoised, `N <= H + 1`; defaults `(4, 2, 6, 8)` reach states with 2 dirty bins | 1.1 s (`(4,2,6,8)`), 0.6 s (`(5,3,3,4)`) |
| `run_all()` | all of the above | 3.2 s |

Finer-grained reference functions, for more specific tests: `g1_precision_ref.scale_test`, `mc`, `mc_paired`,
`eps2`, `colsq`, `colsq_tanh_closed_form`, `bias2`, `skew_correction`, `rn_error`,
`coherent_rn_conv_example`, `fixed_point_chain`, `kappa_sweep`; `g_storage_formats.store`, `store_variance`,
`store_gap`, `sr187_exact_moments`, `msre_closed_form`, `worst_rel_err`.

---------------------------------------------------------------------------------------------------
## Part C — G2: when is binary32 Best-Fit-Decreasing bit-exact?

Weights are (1,8,7) numbers with exponents in `[e_min, e_max]`: `w = (128 + k) 2^(e-7)`, `k in 0..127`,
i.e. integer multiples of `g = 2^(e_min - 7)` with scaled values `W = w/g = (128+k) 2^(e - e_min)`.
"float-BFD" runs REF-BFD of the SPEC with residuals `res <- fl32(res - w)`; "exact-BFD" uses exact
arithmetic. Comparisons of floats are exact, and the sort key is the same. For a weight `w` let
`lsb(w)` be the largest power of two dividing it; `w <= 255 lsb(w)`.

### C1. Exact-subtraction lemma [PROVED]

If `r` is a binary32 number, `w` a weight with `0 < w <= r`, and `r - w <= 2^24 lsb(w)`, then `r - w` is
a binary32 number (so `fl32(r - w) = r - w`).

**Proof.** `r = M ulp(r)` with an integer `M < 2^24`. If `ulp(r) <= lsb(w)`, then `w` is a multiple of
`ulp(r)` and `r - w = M' ulp(r)` with `0 <= M' < 2^24`. Otherwise `r` and `w` are multiples of `lsb(w)` and
`r - w = M'' lsb(w)` with `M'' <= 2^24`. Both are representable (no underflow: all quantities are
multiples of `2^-133`). QED

### C2. C-horizon [PROVED] — the conjecture is true

**Statement.** If `C <= 2^24 g` (`C` any binary32 number, not necessarily a multiple of `g`), every
subtraction in float-BFD is exact and float-BFD = exact-BFD (identical `bin[]`), which equals integer BFD
on the scaled weights with capacity `floor(C/g)`.

**Proof.** Induction on placements: if all residuals are exact so far, the decisions coincide; the
chosen bin has `r >= w` and `r - w < C <= 2^24 g <= 2^24 lsb(w)`, so C1 applies. Scaling by `g` is exact;
if `C/g` is not an integer the common fractional part changes no comparison `r >= w` (weights are
integers) and no ordering of residuals. QED

Not necessary instance-wise (residuals above `2^24 g` are representable when the low bits happen to be
zero; `C <= (2^24 + 128) g` already suffices because `w >= 128 g`), and not necessary as a worst-case
condition either unless `N` is large: see C3.

verified by `exp_c_bfd.py`: 3,000 random instances with `C/g <= 2^24` (one third at exactly `2^24`),
`N <= 120`, exponent spread up to 15, physical scales `g = 2^-60..2^39`: 0 mismatches; 1,500 instances
with generic (non-multiple) binary32 capacity against integer BFD with `floor(C/g)`: 0 mismatches.

### C3. N-horizon, sharp, for s-bit weights and a p-bit accumulator [PROVED; exhaustive checks in C3.5]

This version replaces the first draft of the proof. The draft was correct; this version states the
general `(p, s)` theorem, separates the lemmas, and makes the counting and the multi-bin order argument
explicit.

**Model.** Weights `w > 0` have at most `s` significant bits; `lsb(w)` is the largest power of two
dividing `w`, so

    (W)   w <= (2^s - 1) lsb(w).

(For (1,8,7) weights `s = 8`; subnormal (1,8,7) weights have fewer bits and still satisfy (W).) The
accumulator is a binary format with `p > s` significant bits and round-to-nearest; the proof of (a) uses
only that RN is monotone and that `|RN(y) - y| <= ulp(y)/2`, so the tie rule is irrelevant for (a). The
capacity `C` is any `p`-bit number with `C >= max w`. Both runs process the items in the REF-BFD order
(non-increasing weight) and use the same rule: among the bins with residual `>= w` choose the one that is
smallest in the lexicographic order of `(residual, index)`; if there is none, open a bin with residual `C`.
The exact run updates `r <- r - w`; the float run updates `r <- RN(r - w)`. For binary32 with (1,8,7)
weights there is no overflow (all residuals are `<= C`) and the subnormal spacing `2^-149` is below every
`lsb(w) >= 2^-133`, so the integer model below applies verbatim.

Let `F := floor(2^p / (2^s - 1))` and `H := F + 1`. For `(p, s) = (24, 8)`: `F = 65793`, `H = 65794`.

**Theorem C3.** (a) If `N <= H`, the two runs make the same choice for every item: identical `bin[]` and
bin count (the final residuals may differ). (b) For every `p > s >= 1`, `p >= 2`, with ties-to-even, there
is an instance with `N = H + 1` on which the runs differ: `C = 2^p + 2^s`, then `H - 1` items of weight
`2^s - 1`, then `a = ceil((R+1)/2)` and `b = floor((R+1)/2)` with `R := (2^p mod (2^s - 1)) + 2^s - 1`.
For `(24, 8)` this is exactly kill G2-K5: `C = 2^24 + 256`, `255 x 65793, 129, 128`.

*Definitions.* In the float run a bin is **clean** while every subtraction applied to it was exact and
**dirty** from its first inexact subtraction on. For a dirty bin, `w*` is the item of its first inexact
subtraction, `l := lsb(w*)`, `n` is the number of items placed into it after `w*`, and
`phi(n) := (2^p - (2^s - 1) n) l`.

**Lemma 1 (exact subtraction; C1 with 24 -> p).** If `r` is a `p`-bit number, `0 < w <= r` and
`r - w <= 2^p lsb(w)`, then `r - w` is a `p`-bit number.

*Proof.* `r = M ulp(r)` with an integer `M < 2^p`. If `ulp(r) <= lsb(w)`, `w` is a multiple of `ulp(r)`
and `r - w = M' ulp(r)` with `0 <= M' < 2^p`. Otherwise both are multiples of `lsb(w)` and
`r - w = M'' lsb(w)` with `M'' <= 2^p`. Both forms are representable. QED

**Lemma 2 (entry).** If `RN(r - w*)` is inexact, then `r - w* > 2^p l`, `RN(r - w*) >= 2^p l`, and
`2^p l > (2^s - 1) l >= w* >= ` every later item.

*Proof.* Contrapositive of Lemma 1; RN is monotone and `2^p l` is representable; (W); the order is
non-increasing. QED

**Lemma 3 (floor).** If the same items are placed into a dirty bin in both runs, then after `n`
placements following `w*` its exact residual is `> phi(n)` and its float residual is `>= phi(n)`.

*Proof.* Exact: it starts `> 2^p l` (Lemma 2) and each later item is `<= w* <= (2^s - 1) l`. Float, by
induction: let `rho >= phi(n)` be the float residual, `w'` the next item (`w' <= rho`, it was placed
there), `y := rho - w'`.
(i) `y >= 2^p l`: `RN(y) >= 2^p l >= phi(n+1)` by monotonicity.
(ii) `y < 2^p l` and `lsb(w') >= l`: `y <= 2^p lsb(w')`, so `RN(y) = y >= rho - (2^s - 1) l` by Lemma 1.
(iii) `y < 2^p l` and `lsb(w') <= l/2`: `w' <= (2^s - 1) l / 2` by (W), and `y < 2^p l` gives
`ulp(y) <= l`, so `RN(y) >= y - l/2 >= rho - 2^(s-1) l >= rho - (2^s - 1) l`.
In every case `RN(y) >= min(2^p l, rho - (2^s - 1) l) >= phi(n+1)`. QED

**Lemma 4 (fit).** If `n <= F - 1` then `phi(n) >= (2^s - 1) l`, so both residuals of that dirty bin are
`>= ` every item after `w*`: the bin fits every later item in both runs.

*Proof.* `phi(n) - (2^s - 1) l = (2^p - (2^s - 1)(n + 1)) l >= (2^p - (2^s - 1) F) l >= 0`. QED

**Invariant.** Before decision `k` (`1 <= k <= N`), if decisions `1..k-1` coincided:
(J0) every clean bin has the same residual in both runs (same items, all subtractions exact);
(J1) every dirty bin has `n <= k - 2` (it holds `w*` and `n` later items among the `k - 1` placed ones);
(J2) the lexicographic orders of all bins by (exact residual, index) and by (float residual, index) coincide.

*Proof of (a).* Let `N <= H = F + 1`. (J0)-(J2) hold trivially before decision 1. At decision `k <= N`,
(J1) gives `n <= k - 2 <= F - 1` for every dirty bin, so by Lemma 4 every dirty bin fits the current item
`w` in both runs; by (J0) a clean bin fits in both runs or in neither. The two **fitting sets are equal**,
and by (J2) the lexicographic minimum over that set is the **same bin `b*`** in both runs (or both open a
new bin). (J0) and (J1) after the update are immediate. It remains to show (J2) before decision `k + 1`,
needed only for `k <= N - 1`. Pairs not containing the updated bin keep their residuals. For the pair
`(b*, y)`:
* `y` fits `w`. `b*` preceded `y` in both orders. Its exact residual decreases and its float residual does
  not increase (`RN(r - w) <= r` because `r` is representable); its index is unchanged. So `b*` still
  precedes `y` in both orders.
* `y` does not fit `w`. Then `y` is clean (dirty bins fit), with the same residual `r_y < w` in both runs.
  If `b*` is still clean, both comparisons are between identical numbers. If `b*` became dirty now, Lemma 2
  gives both residuals `>= 2^p lsb(w) > w > r_y`. If `b*` was dirty, then after the update
  `n <= k - 1 <= N - 2 <= F - 1`, and Lemmas 3 and 4 give both residuals `>= (2^s - 1) l >= w > r_y` (`l` of
  `b*`; `w <= w*` by the order). In all cases `y` precedes `b*` in both orders.
* New bin (no bin fit `w`: then no bin is dirty, every old residual is `< w` and equal in both runs). If
  `C - w` is exact, the new bin is clean and every comparison is between identical numbers. If it is
  inexact, Lemma 2 gives both new residuals `>= 2^p lsb(w) > w >` every old residual. Either way the
  order is the same in both runs.
So all `N` decisions coincide. QED

*Proof of (b).* In `[2^p, 2^(p+1))` the spacing is 2, so `C = 2^p + 2^s` is representable and the first
subtraction gives `2^p + 1`, a tie between `2^p` (even significand `2^(p-1)`) and `2^p + 2`: the float
residual is `2^p`, the exact one `2^p + 1`. All later float residuals are integers `< 2^p`, hence exact.
After the `H - 1 = F` items of weight `2^s - 1` the float residual is `2^p - (F - 1)(2^s - 1) = R` and the
exact one `R + 1`. Since `2^s - 1 <= R <= 2^(s+1) - 3`, `1 <= b <= a <= 2^s - 1`: the sequence is
non-increasing, `a, b` have `<= s` bits, and `a` fits in both runs. Float: `R - a = b - 1 < b`, so `b`
opens a second bin. Exact: `R + 1 - a = b`, so `b` fits and the bin is exactly full. QED

*Ties.* Part (a) does not use the tie rule. The instance in (b) uses ties-to-even (the IEEE default and
what `numpy.float32` does); under ties-away the first residual rounds up and the instance does not fail.

*What the proof needs from several bins.* Only (J2) is a multi-bin statement, and it is not automatic: a
dirty bin's float residual can drift below its exact residual by many units (Lemma 3, case iii), so a
priori the two orders could differ between two dirty bins, or between a dirty bin and a clean bin whose
residual lies between its two values, and then best fit would pick different bins. The induction shows
this cannot happen before decision `H + 1`: the orders change only when the chosen bin is updated; the
chosen bin only moves earlier relative to the other fitting bins (which it already preceded in both
orders); and it stays behind every non-fitting bin, which is clean and smaller than the current item,
because a dirty bin keeps both residuals above every remaining item (Lemma 4).

verified by:
* `verify/g1_precision_checks.py::check_bfd_sharp_instances`: the instance of (b) fails at exactly
  `N = H + 1` for all 66 pairs `1 <= s < p <= 12`, and equals kill G2-K5 at `(24, 8)`;
  `check_bfd_binary32_horizon`: in real `numpy.float32` arithmetic the kill instance agrees with exact BFD
  for its first 65794 items and diverges at item 65795.
* `exp_c_bfd.py` (first draft): 2,174 random binary32 instances with `C/g` in `(2^24, 2^44]`, 1,828 of
  them with a non-representable exact residual, 0 mismatches; all-255 family first fails at `N = 65796`.
* C3.5 below: exhaustive search in seven toy formats, including `(6,2)`, `(6,3)`, `(7,3)`.

### C3.5. Exhaustive multi-bin search in toy formats [MEASURED: exhaustive within the stated window]

Code: `scratch/coord-4/g-precision-proof/bfd_horizon_exhaustive.cpp` (plain DFS over all non-increasing
weight sequences, shares prefixes; checks the first decision mismatch, (I) equal fitting sets, (J2), and
Lemma 3 for every dirty bin with its own `l` and `n`) and `bfd_horizon_memo.cpp` (the same search,
memoised on the state "(last weight, bins with both residuals)", dead bins deleted; counts per distinct
state). Weights `m 2^e` with `2^(s-1) <= m < 2^s` and `e` in the listed exponent set; capacities all
`M 2^E` with `2^(p-1) <= M < 2^p` and `E` in the listed range; `N <= H + 1`. Outputs:
`main_runs.jsonl`, `separated_6_2_7_3.jsonl`, `p7s3.jsonl`, `brute_6_2.json`, `brute_separated.jsonl`.

The first draft's toy searches never produced two dirty bins: a clean bin can be dirtied after another
bin is dirty only by an item whose `lsb` is about `2^p` times smaller than the residual, so weight
exponents must span about `p + 1` binades. The "separated" runs below use exponent sets with such a gap.

| `(p, s)` | `H` | weight exponents | capacity `E` | search | instances (`N <= H`) or distinct states | mismatches at `N <= H` | smallest failing `N` | (I), (J2), Lemma 3 violations | states with >= 2 dirty bins |
|---|---|---|---|---|---|---|---|---|---|
| (4, 2) | 6 | 0..2 | 0..3 | DFS | 27,688 instances | 0 | 7 | 0, 0, 0 | 0 |
| (5, 3) | 5 | 0..1 | 0..3 | DFS | 82,304 instances | 0 | 6 | 0, 0, 0 | 0 |
| **(6, 2)** | 22 | 0..2 | 0..4 | DFS | **60,278,240 instances** | 0 | **23** | 0, 0, 0 | 0 |
| **(6, 2)** | 22 | 0..4 | 0..7 | memo | 20,199,113 states | 0 | **23** | 0, 0, — | 0 |
| **(6, 2)** | 22 | {0,1,6,7} | 6..9 | memo | 8,451,527 states | 0 | **23** | 0, 0, — | **8,996** |
| **(6, 3)** | 10 | 0..3 | 0..6 | memo | 7,234,820 states | 0 | **11** | 0, 0, — | 0 |
| **(6, 3)** | 10 | {0,6,7} | 6..9 | memo | 3,586,072 states | 0 | **11** | 0, 0, — | **6,450** |
| **(7, 3)** | 19 | 0..2 | 0..5 | memo | 14,268,886 states | 0 | **20** | 0, 0, — | 0 |
| **(7, 3)** | 19 | 0..3 | 0..6 | memo | 230,704,723 states | 0 | **20** | 0, 0, — | 0 |
| **(7, 3)** | 19 | {0,7,8} | 7..10 | memo | 72,013,037 states | 0 | **20** | 0, 0, — | **293,862** |
| (4, 2) | 6 | {0,1,6,7} | 0..9 | DFS | 127,156 instances | 0 | 7 | 0, 0, 0 | 44 |
| (5, 3) | 5 | {0,6,7} | 5..9 | DFS | 458,196 instances | 0 | 6 | 0, 0, 0 | 153 |
| (5, 2) | 11 | {0,1,5,6} | 5..8 | DFS | 4,837,184 instances | 0 | 12 | 0, 0, 0 | 406 |
| (4, 2) | 6 | 0..9 | 0..12 | memo | 3,086,364 states | 0 | 7 | 0, 0, — | 9,037 |
| (5, 2) | 11 | 0..7 | 0..10 | memo | 11,209,604 states | 0 | 12 | 0, 0, — | 8,869 |
| (5, 3) | 5 | 0..7 | 0..10 | memo | 4,668,841 states | 0 | 6 | 0, 0, — | 10,517 |

("—": the memoised search does not track `n` and `l`; the DFS rows check Lemma 3.) In the separated
`(7, 3)` run there are 303,221 decisions at which two or more dirty bins fit the item and 12,911,460 at
which the chosen bin is dirty while another bin also fits; the order invariant (J2) held in all of them.
Smallest failing instances found (smallest `C`): `(6,2)`: `C = 68 = 2^6 + 2^2`, `3 x 22, 2`;
`(6,3)`: `C = 72`, `7 x 9, 5, 4`; `(7,3)`: `C = 136`, `7 x 18, 6, 4` - all of the form of (b) (with a
different split `a + b = R + 1` for `(7,3)`). The memoised and plain searches agree on every common
setting (`(4,2)`, `(5,3)`, `(6,2)` 0..2).

### C4. What goes wrong beyond the horizons [PROVED by example, all run]

* `C` not binary32-representable: `C = (2^25 + 129) g`, weights `2^25 g, 129 g`, `N = 2`. `fl32(C) =
  (2^25 + 128) g`; exact: one bin; float: the second item does not fit, two bins.
* Drift: residuals in `(2^24, 2^25) l` have spacing `2l`; subtracting an odd multiple of `l` is a tie, and
  ties-to-even moves the float residual by 254 or 256 instead of 255 per item (up to one `l` per placement).
* Absorption: `C = 2^33 g`, weights `255 g`: `fl32(C - 255 g) = C`, bin 0 never fills
  (exact capacity 33,686,018 items).

### C5. Remark: `floor(fl32(r/w))` in the run-sweep L1 [PROVED + fuzzed]

If `r <= 2^24 g` is a multiple of `g` and `w = (128+k) 2^j g`, then `floor(fl32(r/w)) = floor(r/w)`.
Proof: with `q = floor(r/w)` and `r/w` not an integer, `q + 1 - r/w >= g/w > 2^-(8+j)`, while
`r/w <= 2^(17-j)` puts the quotient in a binade with half-spacing `<= 2^-(8+j)`, so the rounded quotient is
`< q+1`; it is `>= q` by monotonicity. `fmod` and `q w` are exact. verified by `exp_c_bfd.py`: 0 mismatches
in 5,104,320 random and adversarial (`r = q w - 1`) pairs and 0 in 1,152,383 pairs at the top of the range.

### C6. Number of distinct weights [PROVED]

`D <= 128 (e_max - e_min + 1)` with equality when all grid values occur: `(k, e) -> (128+k) 2^(e-7)` is
injective because `e = floor(log2 w)` and then `k = w 2^(7-e) - 128`. verified by `exp_c_bfd.py`: 128, 256,
768, 1664 distinct values for `e_max - e_min` = 0, 1, 5, 12.

SPEC benchmark regime (`C <= 32768`, integer weights): `C/g <= 2^15`, far inside both horizons.

---------------------------------------------------------------------------------------------------
## Reproduction and cost

| script | content | wall time (2 shared cores) |
|---|---|---|
| `exp_a_formats.py` | Part A | 4 s |
| `exp_b_final.py` | Part B, sections B5a B5a2 B5b B5b2 B5b3 B5c B6k B6g B6t B6b | 191 s single-threaded |
| `exp_c_bfd.py`, `exp_c_mini.py` | Part C | 41 s, 1 s |
| `kill_snippets/kill_p1_rn_coherent.py`, `kill_p2_sr_bias.py` | the two kill reproductions | < 1 s, 29 s |
| `g_storage_formats.selfcheck()`, `g1_precision_ref.selfcheck()` | fast pytest-able checks | 0.1 s, < 0.1 s |
| `verify/g1_precision_checks.py` (`run_all()`) | fast pytest-able checks for A, B, C (list in B9) | 3.2 s |
| `scratch/coord-4/g-precision-proof/bfd_horizon_exhaustive.cpp`, `bfd_horizon_memo.cpp` | C3.5 (build: `g++ -O3 -fopenmp -std=c++17`; args `p s B Elo Ehi Nmax`, env `EXPS=0,6,7` for an exponent set) | 0.01 s to 12 s per row for rows up to 20 M states (2 cores); the 72 M- and 231 M-state `(7,3)` rows take minutes (not timed) |

Not done / limits: only tanh and quadratic stage families were tested (no ReLU, attention or
normalisation layers); widths 16 to 64 and N up to 768; the worst-case conditioning effect (V4) is
argued, not exhibited numerically; the E4M3 per-tensor power-of-two scale is my choice, not part of
the SPEC.
