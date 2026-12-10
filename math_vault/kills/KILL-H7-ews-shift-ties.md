# KILL-H7 (EWS shift invariance): binary64 rounding decides exact ties in the v2.2 energy-tilt gate, so shifting R moves lambda by O(1)

*Status:* written by the coord-3 adversarial counterexample hunter `cx4` (wave 4), 2026-12-03.
*Resolution:* after this report, h7 added `exact=True` to `shift_advantages` / `ews_baseline_shift`. Every EWS coefficient and decision, including the v2.2 tilt sign, then comes from exact rationals on (R, W). cx4 verified that lambda is then identical for every shift and format (`test_h7_ews_exact_decisions_shift_and_format_invariant`). The default `exact=False` binary64 path keeps the flip and is now documented as such ("binary64 coefficients flip exact ties, cx4"). The script below reproduces that default.
The reproduction script exits 0 in about 0.5 s.

## False statement
`impl/h7_shift_equivariant_lowprec.py`: "A = store(store(x) - store(b_x)) needs no un-shift (shift invariant)" and
(`ews_baseline_shift`) "v2 coefficients are shift invariant; the two non-invariant gates see unshifted values". That is,
`shift_advantages(R, gid, c, stein=True)` does not depend on c beyond rounding.

## Counterexample
B = 40 contexts with EWS active, G = 6, rewards in {0.25, 1.25}, integer energies in [1, 63], fmt b64 (no storage rounding).
Context 6, sample 40 has peers R = [1.25, 1.25, 1.25, 0.25, 1.25] and W = [17, 45, 38, 34, 36]. The failure's energy
equals the peers' mean energy, so the exact energy tilt is ew - LOO = 0.
- c = 0: binary64 gives ew - loo = 0.0, so `dlt * 0 > 0` is False and the gate closes: lambda = 0.
- c = 0.1: binary64 gives ew - loo = -1.1e-16 and dlt < 0, so the gate opens: lambda = 0.4005.
- Result: max |A(R - 0.1) - A(R)| = **0.1296**.

With `c_near=None` the same shift changes lambda by < 1e-12. Over 120 random batches x 4 shifts, 5/480 (R, c) pairs
move some advantage by more than 1e-6. At c = 1000 every lambda also drifts by about 1e-8 relative, from cancellation
in Q = t^2 s0 - 2 t s2 + s3 on shifted data.

## Mechanism
The v2.2 plausibility gate takes a hard decision on the sign of `dlt * (ew - loo64)`. With integer energies and binary
rewards, `ew - loo` is a rational that is exactly 0 whenever the failures' (or successes') mean energy equals the peer
mean. Floating point then decides the sign, and that sign depends on the rounding of x = R - c.
`ews_baseline_shift` runs the binary64 e5 guards. It does not use H7's own exact guards (`outlier_exact`,
`ci_guard_exact`), and the energy-tilt sign has no exact version at all. So the pipeline's hard decisions are not
"exact on the stored inputs".

## What survives
- The LOO path: Thm H7.1 / Cor H7.2 bound held on every one of about 2 400 random ragged / offset / format cases
  (worst err/bound 0.78). The exact unbiasedness of c + b_x for a tau-free c also holds.
- EWS v2 / v2.1 without the c_near gate is shift invariant to 1e-12 on these instances.
- Fix: decide the tilt sign exactly (integer W and dyadic R: an integer comparison on a common grid, as in
  `outlier_exact`). Alternatively, treat `ew - loo == 0` as a tie with an explicit rule (for example "not plausible")
  evaluated on exact rationals.

## Reproduction (self-contained apart from the attacked `impl/` module; exits 0)
Source copy: `scratch/coord-3/wave4/cx/kill_scripts/kill_h7_ews_shift_ties.py`.

```python
"""KILL-H7 (EWS shift invariance): impl/h7_shift_equivariant_lowprec.py states that the shifted pipeline "needs no
un-shift (shift invariant)" and that the "v2 coefficients are shift invariant" (ews_baseline_shift: only the split and
c_near gates see unshifted values).  In binary64 the EWS v2.2 path is NOT shift invariant: the c_near plausibility
gate's energy-tilt sign test  dlt * (ew - loo) > 0  meets EXACT ties (ew - loo = 0 in exact arithmetic, common with
integer energies and binary rewards), and binary64 rounding of the shifted data decides them.  A shift of c = 0.1
flips lambda from 0 to 0.40 and changes the advantage by 0.13 (fmt b64, no storage rounding at all).
Reproduction: B = 40 contexts (EWS active), rewards in {0.25, 1.25}, integer W in [1, 63]."""
import os
import sys
import warnings
from fractions import Fraction

import numpy as np

warnings.filterwarnings("ignore")
_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_d, "impl")) and os.path.dirname(_d) != _d:
    _d = os.path.dirname(_d)
sys.path.insert(0, os.path.join(_d, "impl") if os.path.isdir(os.path.join(_d, "impl")) else "/workspace/claude-work/impl")
import h7_shift_equivariant_lowprec as H7  # noqa: E402
from e5_ews_crossfit_shrinkage import csr  # noqa: E402


def draw(rng):
    B, G = 40, int(rng.integers(2, 9))
    gid = np.repeat(np.arange(B), G)
    p = rng.uniform(0.05, 0.95, B)
    sc, of = rng.choice([1.0, 0.7]), rng.choice([0.0, 0.25])
    R = (rng.random(B * G) < p[gid]).astype(float) * sc + of
    W = rng.integers(1, 64, B * G).astype(float)
    return G, gid, R, W


rng = np.random.default_rng(1)
for _ in range(11):
    G, gid, R, W = draw(rng)                                    # the 11th draw: G = 6, R in {0.25, 1.25}
o, off, inv = csr(gid)
q, c = 40, 0.1                                                  # sample 40 (context 6)
b0, l0, t0 = H7.ews_baseline_shift(R[o], W[o], off, 0.0)
b1, l1, t1 = H7.ews_baseline_shift(R[o] - c, W[o], off, c)
others = [h for h in range(off[q // G], off[q // G + 1]) if h != q]
tilt = sum(Fraction(W[h]) * Fraction(R[h]) for h in others) / sum(Fraction(W[h]) for h in others) \
    - sum(Fraction(R[h]) for h in others) / len(others)
print(f"context {q // G}: peers R = {R[others]}, W = {W[others]}; exact energy tilt ew - loo = {tilt}")
print(f"lambda(c = 0) = {l0[q]:.4f}, lambda(c = 0.1) = {l1[q]:.4f};  |b(c=0.1) + c - b(c=0)| = {abs(b1[q] + c - b0[q]):.4f}")
assert tilt == 0 and l0[q] == 0.0 and l1[q] > 0.3 and abs(b1[q] + c - b0[q]) > 0.1
A0 = H7.shift_advantages(R, gid, 0.0, W=W, stein=True, fmt="b64")
A1 = H7.shift_advantages(R, gid, c, W=W, stein=True, fmt="b64")
print(f"shift_advantages, fmt b64: max |A(R - 0.1) - A(R)| = {np.abs(A1 - A0).max():.4f}")
assert np.abs(A1 - A0).max() > 0.1
# with the c_near gate off, the same shift is invisible (1e-15): the flip is the tie, not the algebra
_, ln0, _ = H7.ews_baseline_shift(R[o], W[o], off, 0.0, c_near=None)
_, ln1, _ = H7.ews_baseline_shift(R[o] - c, W[o], off, c, c_near=None)
assert np.abs(ln1 - ln0).max() < 1e-12
# frequency over random batches
rng = np.random.default_rng(1)
n = bad = 0
for _ in range(120):
    G, gid, R, W = draw(rng)
    A0 = H7.shift_advantages(R, gid, 0.0, W=W, stein=True)
    for c in (0.1, 0.3, 0.5, -2.0):
        n += 1
        bad += np.abs(H7.shift_advantages(R, gid, c, W=W, stein=True) - A0).max() > 1e-6
print(f"random batches: {bad}/{n} (R, c) pairs with max |dA| > 1e-6")
assert bad >= 3
print("KILL-H7 EWS shift invariance: reproduced")
```
