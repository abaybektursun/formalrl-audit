# KILL-H11 (stochastic-rounded store): the (1,8,7) SR store is not EXACTLY unbiased

*Status:* written by `cx5` (coord-3 wave 5), 2026-12-03, and reported to `builder2` / `h11-precision`. *Severity:* the bias is
about 2^-106 of an F7 ulp, which is irrelevant in practice. But the claim is "exactly unbiased" (Thm H11.5), and the fix
costs nothing. *Reproduction:* the script below exits 0 in under 1 s, using exact rationals on the impl's own thresholds.
Source copy: `scratch/coord-3/wave5/cx/kill_scripts/kill_h11_sr_fraction.py`.

## False statement
`impl/h11_certified_fast_decisions.py`:
- `sr7_split`: "up iff k < F or (k == F and Bern(ph)) for k uniform in [0, 2^53), so P(up) = (y + ylo - lo)/(hi - lo) EXACTLY";
- `advantages(..., rng=)`: "SR store of the exact R - c - b_x, E[A_sr | data] = R - c - b_x exactly (Thm H11.5)".

## Counterexample
1. **sr7_split.** y = -683/1024 and ylo = +1e-25. This is a valid double-double: |ylo| is far below ulp(y)/2. The F7 bracket
   [0.6640625, 0.66796875] is correct, but P_impl(up) - P_true(up) = **5.1e-33**.
2. **Pipeline.** `advantages(R, gid, c=0.5, fmt="e7", stein=False, rng)` with
   R = [1e-25, 1, 0, 1 | 0.75, 0, 3e-21, 1] (two contexts; a tiny verifier probability next to binary rewards).
   The exact expectation of the SR store is E[A_sr | data] - (R - c - b_x) = **-1.99e-35** (sample 0) and **+3.39e-36**
   (sample 6). It is exactly 0 on every other sample.

## Mechanism
The impl takes ph = Lh/ulp7 * 2^53, F = F1 + floor(ph) and frac = ph - floor(ph). Here Lh is the double-double low part
with the sign of y applied. When Lh < 0 and |ph| < 1 has bits below 2^-53, frac = 1 + ph is not representable and gets
rounded. `_bern(Fraction(float(frac)))` is then exact for the WRONG probability. A positive low part (floor = 0) is exact.
The pipeline produces such low parts whenever R, c and b_x span more than about 60 binades (tiny rewards, tiny shifts).

## Fix
Use the exact rational fraction `Fraction(ph_raw) - floor(ph_raw)` for the Bernoulli. It is consulted only when k == F,
which has probability 2^-53, so it costs nothing. Alternatively, send the entries with an inexact frac to the existing slow
path. The script checks that the exact fraction reproduces P_true.

## What survives
- The bracket (lo, hi): correct on 36 240 adversarial inputs (F7 numbers, midpoints, +-1 ulp, F7 subnormals, near max F7,
  both signs of the low part).
- The integrality of F1 for H >= 2^-134, and exactness for a non-negative low part.
- The slow path (H < 2^-134 or H >= 2^60) and the l2 != 0 rational path.
- The separation of decisions (on the RN store A) from the SR store (`scratch/coord-3/wave5/cx/h11/sr_exact.py`).

## Reproduction
```python
"""KILL-H11 (SR store not exactly unbiased): impl/h11 sr7_split documents 'P(up) = (y + ylo - lo)/(hi - lo) EXACTLY'
and advantages(..., rng=) documents 'E[A_sr | data] = R - c - b_x' exactly (Thm H11.5).  The Bernoulli threshold is
split as F = F1 + floor(ph), frac = ph - floor(ph) with ph = (low part)/ulp7 * 2^53.  When the double-double low part
has the OPPOSITE sign of y and is tiny (ph in (-1, 0) with bits below 2^-53), frac = 1 + ph is ROUNDED, so P(up) and
E[A_sr] are off (by ~2^-106 of an F7 ulp).  Exact rational evaluation of the impl's own thresholds; no Monte Carlo."""
import os, sys
from fractions import Fraction
import numpy as np
_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_d, "impl")) and os.path.dirname(_d) != _d:
    _d = os.path.dirname(_d)
sys.path.insert(0, os.path.join(_d, "impl"))
import h11_certified_fast_decisions as h11  # noqa: E402


def p_up(y, ylo):
    """exact P(up) implied by sr7: k ~ U{0..2^53-1}, up iff k < F or (k == F and Bern(frac)), frac taken as stored."""
    lo, hi, F, ph, slow = (np.asarray(a).ravel()[0] for a in h11.sr7_split(np.array([y]), np.array([ylo])))
    assert not slow
    return Fraction(float(lo)), Fraction(float(hi)), (Fraction(float(F)) + Fraction(float(ph))) / 2 ** 53


# (1) unit level: y = -683/1024 (not an F7 number), ylo = +1e-25 (|ylo| << ulp(y)/2: a valid double-double)
y, ylo = -683 * 2.0 ** -10, 1e-25
lo, hi, p = p_up(y, ylo)
v = abs(Fraction(y) + Fraction(ylo))
p_true = (v - lo) / (hi - lo)
print(f"sr7_split: bracket [{float(lo)}, {float(hi)}], P_impl - P_true = {float(p - p_true):.3e}")
assert lo <= v < hi and p != p_true

# (2) pipeline level: advantages(R, gid, c, fmt='e7', rng) with a tiny verifier probability among binary rewards
cap = {}
_ebf, _sr7 = h11.ews_baseline_fast, h11.sr7
h11.ews_baseline_fast = lambda *a, **k: cap.setdefault("bx", _ebf(*a, **k))
h11.sr7 = lambda yy, rng, yl=0.0, yex=None: (cap.update(y=np.array(yy), ylo=np.array(yl), yex=dict(yex or {}))
                                              or _sr7(yy, rng, yl, yex))
R, gid, c = np.array([1e-25, 1.0, 0.0, 1.0, 0.75, 0.0, 3e-21, 1.0]), np.repeat([0, 1], 4), 0.5
A, Asr, b = h11.advantages(R, gid, c=c, fmt="e7", stein=False, rng=np.random.default_rng(0))
h11.ews_baseline_fast, h11.sr7 = _ebf, _sr7
bx, Ro = cap["bx"][0], R[np.argsort(gid, kind="stable")]
lo_, hi_, F_, ph_, slow_ = h11.sr7_split(cap["y"], cap["ylo"])
bias = []
for i in range(len(R)):
    if i in cap["yex"] or slow_[i]:
        bias.append(Fraction(0)); continue
    sg = int(np.sign(cap["y"][i]))
    E = sg * (Fraction(float(lo_[i])) + (Fraction(float(hi_[i])) - Fraction(float(lo_[i])))
              * (Fraction(float(F_[i])) + Fraction(float(ph_[i]))) / 2 ** 53)
    bias.append(E - (Fraction(float(Ro[i])) - Fraction(c) - Fraction(float(bx[i]))))
print("advantages(): E[A_sr | data] - (R - c - b_x) per sample =", [f"{float(x):.2e}" for x in bias])
assert bias[0] != 0 and bias[6] != 0 and all(x == 0 for j, x in enumerate(bias) if j not in (0, 6))

# (3) the fix: take the Bernoulli fraction exactly (Fraction(ph_raw) - floor), consulted only when k == F
Lh = Fraction(ylo) * (1 if y > 0 else -1)
ph_raw = Lh / (hi - lo) * 2 ** 53
F1 = (abs(Fraction(y)) - lo) / (hi - lo) * 2 ** 53
fl = ph_raw.numerator // ph_raw.denominator
assert (F1 + fl + (ph_raw - fl)) / 2 ** 53 == p_true
print("KILL-H11 SR fraction rounding: reproduced (exact fix verified)")
```
