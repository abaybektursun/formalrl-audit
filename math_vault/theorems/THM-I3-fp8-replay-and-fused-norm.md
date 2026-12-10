# THM-I3 — Block-128 E4M3 Replay Compression with Unbiased Pass-Through, and a Sync-Free Scaled Sum-of-Squares Global Norm + Clip

**Problem:** I3 (Track G, priority 0). **Coordinator:** math-swarm-4-combinatorial-unification.
**Sources:**
* `notes/coord-4/i3_theory.md` (h2-theorist; proofs);
* `verify/i3_fp8_ref.py` (256-code E4M3 oracle) and `benchmarks/i3_fp8/RESULTS.md` (h2-numerics);
* `notes/coord-4/g1_precision_budget.md` §A (shared format constants).

**Drop-in:** `impl/i3_fp8_replay_and_fused_norm.py` (≤ 250 lines; SR default; fixed pairwise reduction trees).
**Test:** `verify/test_thm_i3_fp8_replay_and_fused_norm.py` (22 tests, < 1 s).
**Kills:** I3-1 … I3-4.

## 0. Actionable recipe

1. **Compress** dispatch/combine replay buffers as E4M3 codes with one E8M0 power-of-two scale per
   1×128 block, `s = 2^⌈log2(amax/448)⌉`. Round the scale **up**: never to nearest (that saturates and
   biases SR) and never to the OCP floor (that clips, kill I3-2). Memory is **1.9845× smaller** than
   `(1,8,7)`; 1.9842× at `H = 2880`, whose 64-column tail block costs one extra scale byte.
2. **Use stochastic rounding (SR) for any buffer whose gradient matters.** SR is the default in `compress`
   and `save_for_replay`. A binary32 scale, if chosen, is also rounded *up*, so nothing clamps at 448. With SR and a non-saturating
   scale, `E[Q(v)] = v` holds bit-exactly, so every consumer *linear* in the buffer has **exactly zero
   gradient drift**. Round-to-nearest drifts by 0.33–3.4% and does not average out (kill I3-3).
3. **The < 1e-3 target is a bias statement, not a per-step one.** One SR step has 0.5–4% relative RMS
   error, zero-mean, averaging like minibatch noise. A per-step error below 1e-3 needs gradient coherence
   `C ≳ 1300` (kill I3-1).
4. **Global gradient norm and clip:** use the scaled sum-of-squares monoid `(k, q) ↦ 4^k·q`, folded over
   a **fixed** reduction tree. The clip factor `c = min(1, τ/(‖g‖+ε))` is written to device memory and
   read by the optimizer: no `.item()`, no host branch.
5. **Guard:** compress iff the modelled transfer time saved exceeds the codec time (`compress_pays`).
   * With the device model (25 GB/s link, 2 TB/s HBM, 5 µs launch) it pays at every shape, including
     `N = 1024` (`H = 2048`: 166 µs saved against 16 µs of codec).
   * With the measured numpy host codec (23–35 ns per element) it never pays, so the guard returns the raw
     `(1,8,7)` buffer bit-for-bit.

   Either way there is zero regression.

## 1. Error of block-128 E4M3 (amax scale)

Per element (proved; format constants in the precision note §A):
* RN: `|Q(v) − v| ≤ max(u|v|/(1+u), 2^-10·s)` with `u = 2^-4`;
* SR: `E Q(v) = v` and `Var Q(v) ≤ max(u²v², 2^-20 s²)`.

**Worst block under RN (proved by Dinkelbach, as in THM-H2 claim 1).**
* Real scale `amax/448`: `R*(b) = (b−1)·256/(448² + (b−1)·272²) = 0.0033878` at `b = 128` (5.82% relative
  RMS), attained by `(448, 272, …, 272)`.
* Power-of-two scale: `R* = (1/17)² = 0.0034602`, attained by a constant block at `272·s`.

*Mean square* (Monte Carlo, ratio of expectations), real scale RN / SR:

| data | real scale, RN / SR |
|---|---|
| Gaussian | 6.6e-4 / 1.3e-3 |
| Student t3 | 5.0e-4 / 1.0e-3 |
| heavy log-normal | 7.6e-5 / 1.5e-4 |

A power-of-two scale costs 6% on Gaussian data and up to 9× on heavy tails, where the real scale puts the
block max exactly on 448. SR costs exactly 2× RN at leading order (`h²/6` against `h²/12`).

## 2. Backward pass-through (proved)

**Theorem 2.1.** With SR and a non-saturating scale (the scale depends only on `amax`, which is unaffected by
the rounding draw):
(a) `E Q(v) = v` elementwise, so the straight-through cotangent (the identity) is the exact Jacobian of
`v ↦ E Q(v)`;
(b) every consumer linear in the stored tensor is unbiased, including the combine buffer and the factor
`Xᵀ dZ` of a weight gradient;
(c) for `g = Σ_t x_t d_tᵀ`, `E‖ĝ − g‖_F² = Σ_{t,i} Var Q(x_ti)·‖d_t‖² ≤ u² Σ_t ‖x_t‖²‖d_t‖²`, so the
per-step relative RMS is at most `u/√C`, where `C = ‖g‖²/Σ_t ‖x_t‖²‖d_t‖²`.

*Proof.* SR is unbiased cellwise. Linearity of expectation then gives (b). For (c), the draws are
independent across elements, and the cross terms vanish. ∎

Nonlinear replay (an expert MLP recompute through SiLU): the SR bias is second order,
`½ Σ_i Var_i ∂²g/∂x_i²`. The measured bias is 1.7e-4 to 8.5e-4 (real scale) and up to 9.6e-4 (power of
two): below 1e-3, but with no uniform guarantee.

## 3. Scaled sum-of-squares monoid (proved)

State `(k, q)` with `k ∈ Z` and `q ∈ fp32`, representing `4^k q`.
* Leaf `x = m·2^k` with `m ∈ [½, 1)` maps to `q = fl(m²)`.
* Merge: `k = max(k₁, k₂)`, `q = fl(q₁·4^{k₁−k} + q₂·4^{k₂−k})`.
* Norm: `ldexp(fl(√q), k)`.

`φ(k, q) = (k, 4^k q)` is injective and maps the merge onto `(max, +)`, so the merge is exactly associative
in real arithmetic.

For nonzero states `¼ ≤ q ≤ N`, so `q` never overflows or underflows, and scaling by a power of 4 is exact
except into subnormals. The total underflow loss is at most `N·2^-124` relative. All terms are
non-negative, so over a tree of depth `d`, `|Ŝ − S| ≤ γ_{d+1}·S` with `u = 2^-24`. That gives
`|‖ĝ‖ − ‖g‖|/‖g‖ ≤ ((d+1)/2 + 1)u` and `|ĉ − c|/c ≤ ((d+1)/2 + 2)u`: about 1.1e-6 at `N = 2^34` with a
SIMD tree per tile. Measured errors are 1.2e-8 to 2.3e-8 for inputs from 1e-30 to 1e30, where plain fp32
underflows to 0 or overflows to inf.

Edge cases, all tested:
* All-zero and empty arrays (e.g. an idle expert) are the identity `(K_MIN, 0)` with no NaN (kill I3-4).
* A norm above `FLT_MAX` still clips correctly.
* An unclipped step is bit-identical.
* fp32 is associative only up to the bound, so the reduction tree must be fixed for reproducibility.

*Adjoint of the clip* (normally not differentiated): `ḡ = c·ȳ − (τn/(n+ε)²)·ĝ(ĝ·ȳ)` for `n + ε > τ`, and the
identity below. A finite-difference check agrees to 4e-10.

## 4. Bytes and guard at production shapes

Baseline `(1,8,7)`: 2 bytes per element. Compressed: 1 byte per element plus 1 byte per 128-block per row.

| N | H | (1,8,7) MiB | E4M3+E8M0 MiB | ratio | modelled time saved (µs) | modelled codec (µs) | guard (device) | guard (numpy host) |
|---|---|---|---|---|---|---|---|---|
| 1024 | 2048 | 4.0 | 2.02 | 1.9845 | 166 | 16 | compress | raw |
| 1024 | 2880 | 5.6 | 2.83 | 1.9842 | 234 | 19 | compress | raw |
| 1024 | 6656 | 13.0 | 6.55 | 1.9845 | 541 | 30 | compress | raw |
| 2048 | 4096 | 16.0 | 8.06 | 1.9845 | 666 | 35 | compress | raw |

The full table for `N` up to 32768 and `H ∈ {2048, 2880, 4096, 6656}` is in `benchmarks/i3_fp8/RESULTS.md`
§1. The ratio is constant in `N`; time saved and codec time both scale linearly.

## 5. Prior art (`notes/coord-4/literature/prior_art_I3_D7.md`)

Known:
* DeepSeek-V3: E4M3 1×128 activation tiles, FP8 dispatch with power-of-two scales.
* The MXFP8 recipe: round the power-of-two scale up.
* FP8-LM and COAT.
* Sync-free foreach clipping in PyTorch.

The FP8 sources read use RN throughout; no SR-versus-RN comparison was found. New here:
* the exact worst cases `R*`;
* the exact zero-drift theorem for SR with a non-saturating scale, and the coherence bound `u/√C`;
* the measured RN drift that does not average out;
* the scaled-ssq monoid's overflow-free proof and error bound, with its edge cases.

## 6. Not proven

* No uniform SR bias bound through nonlinear replay.
* The RN coherence threshold `C ≳ 660` is a heuristic.
* Coherence has not been measured on real training traces.
* Timings are host numpy and a device model, not a device kernel.
