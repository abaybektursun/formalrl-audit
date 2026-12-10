# coord-4 wave-2 adversarial audit: H2 (Hadamard + block E2M1), D3 (sharded loss), G3 fluid sanity

Auditor: h-hunter (counterexample hunter). Attacks were written from the claim statements, without reading the
H2 or D3 agents' code. Scratch: `scratch/coord-4/h-hunter/` (`h2_lib.py`, `h2_1.py`, `h2_2.py`, `h2_3.py`,
`d3_attack.py`, `d3_2_span.py`, `d3_34.py`, `g3_attack*.py`). Every kill file below contains a self-contained
python snippet. All were extracted and run: exit 0, under 3 s each (H2-1 enumerates 2^16 sign matrices).

Key tool: for one block, e(s) = sum_i (|x_i| - s Q(|x_i|/s))^2 is continuous and piecewise quadratic, with breakpoints
|x_i|/m_k at the 7 grid midpoints. The **exact** global optimum scale is the best clipped vertex of each piece,
O(7b log 7b). Every H2 statement below is checked against this exact optimum, not a search heuristic.

| claim | verdict | kill file | one-line certificate |
|---|---|---|---|
| H2-1 RHT never increases E[MSE] | **KILLED** | `kills/KILL-H2-1-rht-never-increases-mse.md` | exact E over all 2^16 sign matrices: on-grid block 0 -> 0.0752; generic N(0,1) block 0.00294 -> 0.00802; rotation hurts in 101/200 Gaussian, 81/200 uniform blocks |
| H2-2 amax/6 within X% of optimal MSE | **KILLED** (sup ratio = +inf, attained) | `kills/KILL-H2-2-amax-scale-within-x-percent.md` | (4,3,1.5,0..): MSE_opt = 0 at s = 1, MSE_amax = 0.00868. Typical: median 1.32 / p99 3.03 / max 4.49 (b = 16) |
| H2-3 RN of the scale to (1,8,7) harmless | **KILLED at the edges**, survives in the normal range | `kills/KILL-H2-3-scale-rounding-harmless.md` | normal range: extra SSE <= b amax^2 (d/3 + d^2), worst seen 9.5e-4 ||x||^2. **Subnormal** amax <= 2.75e-40: the scale rounds to 0, is reset to 1.0, and the block is wiped (100%). NaN -> -6 (laundered); +inf -> -inf plus NaNs; ties not odd (Q(5) = 4, Q(-5) = -6) |
| H2-4 s_opt always >= (or <=) amax/6 | **KILLED both ways** | `kills/KILL-H2-4-opt-scale-one-sided.md` | (6.2, 4x15): s_opt = 1.00435 < 1.0333; (4,3,1.5): s_opt = 1 > 0.667. True bracket: amax(1 - sqrt(b-1)/6)/6 <= s_opt <= 4 amax |
| H2-5 unimodal, so golden-section finds the optimum | **KILLED** | `kills/KILL-H2-5-unimodal-golden-section.md` | explicit 16-block: 5 strict local minima; GSS on [amax/10, amax/3.5] gives 3.32x the interior optimum; misses in 1209/3000 Gaussian blocks |
| D3-1 (max, sum-exp) exact for any split | **KILLED** (unguarded) | `kills/KILL-D3-1-maxsumexp-monoid-nan.md` | identity + identity -> NaN; one all-masked shard poisons a valid row (NaN vs 1.3133); +inf -> NaN. The guarded combine is exact (in snippet) |
| D3-2 JSD in one round, O(1) scalars/shard | false; **no new kill file**, duplicate of `kills/KILL-D1-onepass-jsd-and-canonical-basis.md` (lead's instruction) | see section below | gradient-span rank R(u) = 2n for n = 2,4,6,8 at 50 digits (KL: 3). **The suggested pointwise mixed-Hessian certificate FAILS: its rank is 4 for every n** |
| D3-3 backward of a one-round loss is local | **KILLED** | `kills/KILL-D3-3-backward-no-extra-comm.md` | smooth L = prod z: same message (L = 0), dL/dz_A = 30 vs 14. max with ties: B's gradient (0,0) vs (1,0) |
| D3-4 (1,8,7) softcap CE stats, rel err <= c u | **KILLED** | `kills/KILL-D3-4-softcap-ce-bf16-relative.md` | CE = 1.36e-9: relative error 2.2e8 u even with a consistent shift. softcap' from bf16 z: 0 vs 1.8e-4. The absolute error <= u survives |
| G3 fluid closed forms vs LP | **SURVIVED** for alpha_w > 0; alpha_w = 0 defect | `kills/KILL-G3-F1-alpha-zero-crash.md` | pre-fix: OverflowError (rho < 1), infinite loop (rho = 1). FIX 1 (02:07Z) now raises ValueError but over-rejects: (10,1,0,2, r = 1) has an optimum of 21 at K = 4 |

## Notes per item

**H2-1.** Orthogonality makes the error rotation-invariant, so only the block statistics matter. Gaussianisation lowers
the crest factor of spiky blocks and raises it for flat or near-grid ones. One-hot and two-hot blocks are unaffected
(error 0 both ways). A ramp block improves (ratio 0.82). Any true statement must be distributional, or use a per-block
or per-tensor guard (rotate only if the kurtosis exceeds a threshold).

**H2-2/H2-4/H2-5.** There is a single mechanism: the grid is not uniform, so mapping the block maximum to 4 or 3 can beat
mapping it to 6 (s > amax/6), and clipping one outlier can put a cluster on the grid (s < amax/6). With 7b quadratic
pieces, a search over the exact pieces is cheaper and safer than any unimodal search. Recommended practice for the H2
agents: compute s* exactly, or at minimum seed at amax/6, amax/4 and amax/3.

**H2-3.** `float_formats.quantize_fp4_e2m1_block` was not edited. Its behaviour is reported as-is: subnormal zeroing via
the `scale > 0 -> 1.0` guard, NaN laundering via `NaN > 0 == False`, and argmin tie-breaking toward -infinity. Any H2
theorem that cites this quantizer must either assume finite blocks with amax >= 6*2^-126 or use its own quantizer.
The tie bias matters for bf16 inputs, where exact ties have positive probability.

**D3-2 (important for the theorist).** JSD couples shards only through the two normalisers, so at every point the mixed
Hessian between shards factors through 4 directions. An Abelson-type pointwise bound therefore proves only k >= 4.
The obstruction shows up only in the union of column spaces over different shard-B data, i.e. the gradient span. The
singular values of that span decay geometrically (2.4e-25 at n = 8), which hints that epsilon-approximate one-round
protocols with O(log 1/epsilon) scalars exist (open). The exact two-round protocol sends 4 scalars, then 1.

**D3-3.** Locality holds iff the forward is an all-reduce or all-gather of C^1 summaries under a combine whose partial
derivative with respect to shard p is a function of (total, phi_p): sums, and the guarded (max, sum-exp) away from ties.
Non-cancellative combines (product at zero) and idempotent ones (max with ties) need lifting.

**G3.** Re-run against the fixed file (`scratch/coord-4/h-hunter/g3_attack3.out`): 395 random instances, **0 mismatches**
with the per-K LP over [Kmin, Kmin+40] plus K_closed +- 4. 5 instances hit the 60 s LP timeout, which is not a closed-form
failure. The first 300-instance run against the pre-fix file agreed with the LP to 1e-7 once
the LP's K range covered the closed-form K. The 9 flagged "mismatches" were LP-range artefacts (K = 105-372 vs a cap at
Kmin + 80), all re-verified.

## Follow-up conjectures (for FRONTIER_QUEUE; not appended by the auditor)
1. H2: exact supremum of (SSE(amax/6) - SSE(s*))/||x||^2 over blocks of size b (lower bound 0.0265 at b = 16 found by
   search); is it attained by a two-level block?
2. D3: one-round epsilon-approximate JSD with O(log 1/epsilon) scalars per shard (Chebyshev moments of e^{x}, e^{y}),
   given the geometric singular-value decay of the gradient span.
3. H2 x D3: does a per-block "rotate or not" bit (1 extra bit per block) recover min(MSE, E_D MSE) with a provable
   bound, and what does it cost on the wire?

## D3-2 certificate (kept here, not as a kill; the claim is already refuted in KILL-D1)

**Certificate (for C^1 encoders phi_p and decoder F).** Fix shard A's data u = (x_A, y_A) in R^{2n}. For every
configuration v of the other shards, grad_u J(u, v) = D phi_A(u)^T grad_a F(...) lies in the row space of D phi_A(u),
which has dimension <= k. So k >= R(u) := rank span_v { grad_u J(u, v) }. At 50 digits, stacking 2n + 6 random v
(P = 2, shard B of the same size n):

| n per shard | JSD R(u) | smallest kept sigma ratio | next (noise) | KL(p‖q) R(u) |
|---|---|---|---|---|
| 2 | 4/4 | 1.7e-4 | 0 | 3 |
| 4 | 8/8 | 3.2e-11 | 0 | 3 |
| 6 | 12/12 | 4.6e-17 | 0 | 3 |
| 8 | 16/16 | 2.4e-25 | 0 | 3 |

So any differentiable one-round protocol needs k >= 2n scalars from each shard (n <= 8 certified at 50 digits).
KL sits at exactly 3, matching its 3-scalar monoid. For n >= 12 the singular values fall below the 50-digit floor,
which itself shows the decay is fast: approximate protocols with few scalars exist.

**Dead-end warning: the pointwise mixed Hessian does NOT certify this.** The Abelson-type bound rank(d^2 J/du dv) <= k at
a *single* point gives nothing here. The closed-form JSD Hessian (matched to mp.diff at 1.7e-52) has
rank H_{(xA,yA),(xB,yB)} = **4 for every n** (n = 2..12), and rank 2 for x alone. JSD couples shards only through the
global normalisers, so each pointwise mixed Hessian factors through 4 directions. The column spaces *rotate* with v, and
only their union (the gradient span above) grows with n. Do not try to prove D3-2 lower bounds with the pointwise rank.

```python
import numpy as np, mpmath as mp
mp.mp.dps = 50
def grad_u(xA, yA, xB, yB, kl=False):
    x, y, n = xA + xB, yA + yB, len(xA)
    Zp = mp.fsum(mp.e**t for t in x); Zq = mp.fsum(mp.e**t for t in y)
    p = [mp.e**t / Zp for t in x]; q = [mp.e**t / Zq for t in y]
    if kl: gp = [mp.log(a / b) + 1 for a, b in zip(p, q)]; gq = [-a / b for a, b in zip(p, q)]
    else:  gp = [mp.log(2 * a / (a + b)) / 2 for a, b in zip(p, q)]; gq = [mp.log(2 * b / (a + b)) / 2 for a, b in zip(p, q)]
    sp = mp.fsum(a * b for a, b in zip(p, gp)); sq = mp.fsum(a * b for a, b in zip(q, gq))
    return [p[i] * (gp[i] - sp) for i in range(n)] + [q[i] * (gq[i] - sq) for i in range(n)]
rs = np.random.default_rng(7); rnd = lambda k: [mp.mpf(float(v)) for v in rs.standard_normal(k)]
def span_rank(n, kl):
    xA, yA = rnd(n), rnd(n); G = mp.matrix(2 * n, 2 * n + 6)
    for j in range(2 * n + 6):
        for i, v in enumerate(grad_u(xA, yA, rnd(n), rnd(n), kl)): G[i, j] = v
    sv = sorted([abs(s) for s in mp.svd_r(G, compute_uv=False)], reverse=True)
    return sum(1 for s in sv if s > mp.mpf(10)**-40 * sv[0])
for n in (2, 4, 6, 8):
    rj, rk = span_rank(n, False), span_rank(n, True); print(n, rj, rk)
    assert rj == 2 * n and rk == 3
```

**What is true instead.** (1) JSD *is* exact in **two rounds**. Round 1 all-reduces the (max, sum-exp) states of x and y
(4 scalars). Round 2 has each shard send one scalar, sum_{i in shard} [p_i log p_i + q_i log q_i - 2 m_i log m_i]/2, and
the backward needs no further round. (2) Over one round the exact cost is Theta(n) scalars per shard, i.e. the protocol
ships the shard. (3) The fast singular-value decay suggests that one-round epsilon-approximate protocols with
O(log(1/epsilon)) scalars exist (for example moments of e^{x}, e^{y} on a Chebyshev basis). That is an open follow-up,
not proven here.

## Wave 2b (retargeted by the lead): I3 and D7 (priority 0)

D3-2 was dropped as a duplicate of KILL-D1, and the row-sharded-W attacks were superseded by this retarget, so they
were **not done**. E4M3 here is a bit-exact OCP E4M3FN RNE implementation (`scratch/coord-4/h-hunter/e4m3.py`); note that
`verify/float_formats.py` advertises fp8_e4m3 but does not implement it. All 9 snippets below exit 0 in under 0.6 s.

| claim | verdict | kill file | certificate |
|---|---|---|---|
| I3: block-128 E4M3 + STE drift < 1e-3 | **KILLED** | `kills/KILL-I3-1-e4m3-gradient-drift-1e-3.md` | Gaussian A, random G: 2.57e-2 (26x). Holds only for coherent G (9.2e-4). One outlier 1e6x flushes all 127 block-mates. Even (1,8,7) gives 1.66e-3 |
| I3: pow2 scale always as good as real | **KILLED both ways** | `kills/KILL-I3-2-pow2-scale-always-as-good.md` | (448..240)/3: real exact vs pow2 2.7e-2; (1,1.125,1.25,1.5): pow2 exact vs real 3.0e-2. OCP-MX floor scale clips 511 -> 448 (12.3%) |
| I3: RN unbiased enough | **KILLED** | `kills/KILL-I3-3-rn-unbiased-enough.md` | constant channel 1.0625-: RN rel. err 5.88e-2 at N = 128, 4096 and 65536 (no decay); SR 8e-5 |
| I3(b): scaled-ssq norm + clip safe | **KILLED** | `kills/KILL-I3-4-scaled-ssq-norm-clip-edges.md` | ONE all-zero array gives a NaN norm and all grads NaN (scaled); 2e19 gives inf and the clip zeroes all grads (naive); 1e-23 gives norm 0; +inf gives NaN; sequential fp32 accumulation -29% |
| D7: ragged last tile (320/1024) | **KILLED** for fill 0 / pre-cap -inf | `kills/KILL-D7-1-ragged-tile-padding.md` | confident row: CE 7.9e-3 vs 6.2e-13 (`other=0.0`); post-softcap -inf is exact |
| D7: masked rows (t = -1) | **KILLED** | `kills/KILL-D7-2-masked-rows.md` | all-masked mean = NaN; 0*NaN padding row = NaN; t = -1 indexes column M-1 and the in-place grad corrupts it |
| D7: softcap saturation | **KILLED** (naive forms) | `kills/KILL-D7-3-softcap-saturation.md` | exp-ratio tanh NaN for x >= 1331 (tau = 30); fp32 1 - tanh^2 = 0 at x = 300 (true 8.2e-9) |
| D7: entropy LSE - sum p z | **KILLED** | `kills/KILL-D7-4-entropy-cancellation.md` | H_true 3.69e-7, naive fp32 0 (rel 1). Stable (m, t, w) monoid: rel 1.8e-8 offline, 1.8e-6 online over 7 ragged tiles |
| D7: 3-scalar collective, empty shard | **KILLED** (unguarded) | `kills/KILL-D7-5-empty-shard-3scalar.md` | masked shard gives NaN; masked target gives z_y = -inf, CE = inf, CE*0 = NaN |

Implementation guidance distilled for the I3/D7 impl authors (all select-based, zero host syncs). Mask logits **after**
the softcap with -inf. Guard (-inf, 0) shards and zero-norm leaves. Use where() rather than multiply-by-0. Use
safe_t = max(t, 0) for gathers. Divide by max(N_active, 1). Use the overflow-free tanh and compute sech^2 from the
pre-cap x. Compute entropy through the (m, t, w) monoid. Use a ceil power-of-two or real E4M3 scale (not MX floor),
SR for unbiasedness, and an outlier side buffer for blocks with amax/median > 1e4.
