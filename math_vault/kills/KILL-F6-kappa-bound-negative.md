# KILL-F6 (kappa_bound fails open): the "certified m >= kappa" is negative near the Pi singularity

*Status:* written by `cx5` (coord-3 wave 5), 2026-12-03, and reported to `builder2` and `f6-theorist` with the one-line fix.
**Resolution:** FIXED by `builder2` (kappa_bound now returns inf unless rel_y and da are below 1e-6). The script reports
FIXED, and the regression test is `test_f6_kappa_bound_never_negative` in `scratch/coord-3/wave5/cx/test_cx5_fuzz.py`. *Severity:* low. It cannot be
reached through `certify_postnorm`, but it breaks the documented contract of a public helper. *Reproduction:* the script
below exits 0 in about 1 s and reports whether the installed impl is fixed. Source copy:
`scratch/coord-3/wave5/cx/kill_scripts/kill_f6_kappa_bound_negative.py`.

## False statement
`impl/f6_exact_kappa.py` (re-exported by `impl/f6_extrapolation_certificate.py`), `kappa_bound`: "Certified m >= kappa(Pi(u))
= ||DPhi|_T||_2 (deterministic, binary64)".

## Counterexample
- Block: d = 8, r = 2, W1 ~ N(0, 1), W2 = -u t^T/|t|^2 with t = tanh(W1 u). Then y = u + W2 t has |y| = 4.7e-16, which is
  rounding level.
- `kappa_bound` returns **m = -2.4e30** with rel_y = 54.7.
- This happens on 1942 of 2000 random near-singular blocks.

## Mechanism
The impl computes m = sqrt(d)/(|y| (1 - rel_y)) * sqrt(1 + max(0, lam)), where rel_y bounds the relative error of the
computed |y|. When rel_y >= 1 the computed |y| is inside its own error ball (the true y may be 0), and the factor
(1 - rel_y) changes sign.

`certify_postnorm` survives by accident. It forms ny = |y| (1 - rel_y) < 0, which gives Y < 0 and L = inf, so it never
certifies. Any caller that uses `kappa_bound` alone as a contraction monitor (m < 1) is fooled.

## Fix
`if rel_y >= 1: return inf, rel_y, da`. More generally, return inf whenever the computed |y| does not exceed its radius.

## What survives
- `kappa_bound` is a valid upper bound whenever rel_y < 1: 50-digit SVD oracle, 400 adversarial blocks, min m/kappa = 1 + 1.8e-15.
- `certify_postnorm` never certifies in this regime.

## Reproduction
```python
"""KILL-F6 (kappa_bound fails open): impl/f6_exact_kappa.kappa_bound ('Certified m >= kappa(Pi(u))') returns a NEGATIVE m
whenever its own relative radius of |y| is >= 1 (|y| at rounding level, i.e. u + F(u) ~ 0: the Pi singularity), because
m = sqrt(d)/(|y| (1 - rel_y)) * ... .  certify_postnorm is not fooled (|y|(1 - rel_y) < 0 -> L = inf), but any caller
that uses kappa_bound as a contraction monitor (m < 1 => contracting) is."""
import math, os, sys
import numpy as np
_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_d, "impl")) and os.path.dirname(_d) != _d:
    _d = os.path.dirname(_d)
sys.path.insert(0, os.path.join(_d, "impl"))
import f6_extrapolation_certificate as F6  # noqa: E402
from f6_exact_kappa import kappa_bound  # noqa: E402

rng = np.random.default_rng(0)
d, r = 8, 2
W1 = rng.standard_normal((r, d))
u = rng.standard_normal(d); u *= math.sqrt(d) / np.linalg.norm(u)
t = np.tanh(W1 @ u)
W2 = -np.outer(u, t) / (t @ t)                           # u + W2 tanh(W1 u) = 0 up to rounding
y = u + W2 @ t
m, rel_y, da = kappa_bound(W1, W2, u)
print(f"|y| = {np.linalg.norm(y):.3e}, rel_y = {rel_y:.3g}, kappa_bound m = {m:.3e}")
assert rel_y >= 1                                        # the computed |y| is inside its own rounding radius
if m < 0:
    print("BUG PRESENT: a 'certified' upper bound on a norm is negative")
else:
    assert m == math.inf, m                              # the only correct answer here
    print("FIXED: kappa_bound returns inf when rel_y >= 1")
c = F6.certify_postnorm(W1, W2, u, tier="exact")
assert not c["certified"]
cnt = 0
for trial in range(2000):                                 # frequency on random near-singular blocks
    rr = int(rng.choice([1, 2, d])); A = rng.standard_normal((rr, d)); uu = rng.standard_normal(d)
    uu *= math.sqrt(d) / np.linalg.norm(uu); tt = np.tanh(A @ uu)
    B = -np.outer(uu, tt) / (tt @ tt) + rng.standard_normal((d, rr)) * 10 ** rng.uniform(-18, -14)
    cnt += kappa_bound(A, B, uu)[0] < 0
print(f"negative m on {cnt} / 2000 near-singular random blocks")
print("KILL-F6 kappa_bound negative m: reproduced")
```
