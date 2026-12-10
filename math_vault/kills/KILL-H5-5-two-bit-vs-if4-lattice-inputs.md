# KILL-H5-5 — the 2-bit set does not beat IF4 on every input distribution

**Claim (H5-5).** "The 2-bit set {none, RHT} × {FP4, INT4} × {amax/6, amax/4} (`TWO_BIT`) beats IF4 on every input
distribution."

**What survives.** `TWO_BIT ⊇ IF4 = {none/a6, none/i6}`, the scales are computed identically, and selection uses the
post-rounding true error. So `TWO_BIT` is **never worse** than IF4 per block, for both `fp64` and `e4m3` scale
formats. On the dense families it is clearly better. Measured `TWO_BIT/IF4` tensor SSE ratios: Gaussian 0.81, t3
0.65, log-normal 0.64–0.79, spike + noise 0.26–0.95, sparse 0.40–0.67, uniform 0.93.

**Counterexample (no strict, or no material, improvement).**
1. *Ternary blocks* `{−α, 0, +α}` (BitNet-style) with `α = 6·2^j`: `amax/6` is exact in every scale format, so IF4
   and `TWO_BIT` both give exactly 0 error and there is no improvement. With a generic `α` and E4M3 scales, `TWO_BIT`
   does win (3.3×), because the a4/i4 scale rounds differently. So ternary is a counterexample only for
   scale-friendly `α`.
2. *INT4-lattice inputs* (re-quantising an INT4-QAT checkpoint): each block is `c·k`, with `k ∈ {−7..7}`, one
   entry at ±7 and a log-normal `c`, plus a perturbation of σ = 0.01 of a lattice step. IF4's INT candidate is
   (nearly) exact, and the extra side bit buys **0.01%** (fp64 scales, ratio 0.9999, under 0.1% of blocks improved) and
   **0.15–0.5%** (E4M3 scales, ratio 0.995–0.9985, about 0.3% of blocks improved; 4k-block snippet and 16k-block scratch run). Advertised: 19–35%.

```python
import sys
import numpy as np
sys.path.insert(0, "impl")
import h5_best_of_k_fp4 as h
rng = np.random.default_rng(1)
nb, b = 1 << 12, 16
t = rng.choice([-1.0, 0.0, 1.0], (nb, b)); t[:, 0] = 1.0
t *= 6.0 * 2.0 ** rng.integers(-8, 8, (nb, 1))          # alpha = 6 * 2^j
for fmt in ("fp64", "e4m3"):
    assert h.candidate_sse(t, b, h.IF4, fmt).min(0).sum() == 0 == h.candidate_sse(t, b, h.TWO_BIT, fmt).min(0).sum()
q = rng.integers(-7, 8, (nb, b)).astype(float); q[np.arange(nb), rng.integers(0, b, nb)] = 7 * rng.choice([-1, 1], nb)
x = (q + 0.01 * rng.standard_normal((nb, b))) * np.exp(rng.normal(0, 1, (nb, 1)))
g = rng.standard_normal((nb, b))
for fmt in ("fp64", "e4m3"):
    E2, E1 = h.candidate_sse(x, b, h.TWO_BIT, fmt).min(0), h.candidate_sse(x, b, h.IF4, fmt).min(0)
    G2, G1 = h.candidate_sse(g, b, h.TWO_BIT, fmt).min(0), h.candidate_sse(g, b, h.IF4, fmt).min(0)
    print(fmt, E2.sum() / E1.sum(), np.mean(E2 < E1), G2.sum() / G1.sum())
    assert np.all(E2 <= E1)                       # never worse (survives)
    assert E2.sum() / E1.sum() > 0.99             # but < 1% gain on lattice inputs ...
    assert G2.sum() / G1.sum() < 0.85             # ... against ~19% on Gaussian
```

**What is true instead.** Restate the claim as: "`TWO_BIT` is never worse than IF4 per block. On Gaussian,
Student-t, Laplace, log-normal and sparse blocks it reduces SSE by 7–35%. On lattice-aligned inputs (ternary,
INT4-requantisation) the gain vanishes." When the input is known to be INT4- or ternary-aligned, the second side bit
should be dropped (`IF4_46`). A data-driven guard can measure the selector histogram on a calibration batch: if the
rotated or a4/i4 classes are picked in fewer than about 2% of blocks, keep the 1-bit set.
