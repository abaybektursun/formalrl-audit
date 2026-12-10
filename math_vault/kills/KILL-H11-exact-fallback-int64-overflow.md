# KILL-H11 (exact fallback overflows): ews_coefficients_fast does not give decisions identical to the exact EWS rule

*Status:* written by the coord-3 adversarial counterexample hunter `cx5` (wave 5), 2026-12-03. Reported to `builder2` and
`h11-precision` with the fix. **Resolution:** `builder2` FIXED it (`int(n[q])`) within minutes. The script pins the
mechanism (it evaluates the pre-fix int64 expression against Python integers on the instance) and reports whether the
installed impl is fixed; it exits 0 in both cases. *Reproduction:* the script below exits 0 in about 1 s, through `impl/h11_certified_fast_decisions.py` and
`impl/h7_shift_equivariant_lowprec.py`. Source copy: `scratch/coord-3/wave5/cx/kill_scripts/kill_h11_outlier_int64.py`.

## False statement
`impl/h11_certified_fast_decisions.py`, docstring (1) and Thm H11.1-2:
"`ews_coefficients_fast(R, W, off)` = `h7.ews_coefficients_exact`: IDENTICAL decisions (active, Q > 0, CI, outlier, v2.1
strata, v2.2 sign / band) ... exact rationals only for contexts with an ambiguous decision."

## Counterexample (natural inputs, default constants except z)
- Data: B = 32 contexts, G = 4, binary rewards, continuous score energies W ~ U(0.5, 3). Context q = 16 has one sample
  with 30x energy, which makes its three peers energy outliers under the exact v2 rule.
- z = 6.214463618964793 is the binary64 value nearest to q's exact CI boundary N^2 = z^2 m var. This makes the binary64
  CI decision ambiguous, so q is flagged and recomputed by `_exact_ctx`.
- Result: `h7.ews_coefficients_exact` gives lam = 0 for samples 65 and 66 (they are outliers), while
  `ews_coefficients_fast` gives **lam = 0.5129**. The CI guards agree.
- Through the public `force=[q]` API at the default z = 1.645, samples 65, 66 and 67 all differ.
- Frequency: 101 of 400 random worlds of this kind (B in {32, 64}, G in {2, 4}, outlier factor 4-30); 56 of 300 forced runs.

## Mechanism
In `_exact_ctx`:

    if r_out is not None and n[q] >= 2 and (NG - n[q]) * rd * (Sw[q] - w[g]) > rn * int(n[q] - 1) * (S0 - Sw[q]):

`n = np.diff(off)` is int64, so `NG - n[q]` is a numpy int64 scalar. `Sw[q] - w[g]` is the exact peer-energy sum on the
common grid 2^-EW, where EW = 53 for continuous W. The product is about 62 * 52 * 2^53, above 2^63, and numpy wraps it
silently ("RuntimeWarning: overflow encountered in scalar multiply"). The wrapped left side is smaller than the
right side, so the outlier is not detected. `h7.outlier_exact` computes `ng = NG - int(n[q])` as a Python int and is correct.

The fast binary64 path cannot catch this. The bug sits exactly in the code that is supposed to settle ambiguous contexts,
and it is reached whenever a context containing an outlier is ambiguous for any other reason (CI boundary, v2.2 tie, `force=`,
or `ews_baseline_fast`'s bitwise re-check).

## Fix
`int(NG - n[q])`. More generally, cast every numpy scalar to `int` before it meets a Python big integer.

## What survives
- The binary64 ball arithmetic and the certification logic of `_fast`. The differential fuzz found 0 mismatches in 1600 runs on
  tie-heavy binary/integer data, {0, 0.5, 1} rewards, signed R, R > 1, magnitudes 1e+-60, ragged/singleton contexts,
  B near n_min, all gate variants, and b32/e7/f7 baselines bitwise against `exact=True`
  (`scratch/coord-3/wave5/cx/h11/diff_fuzz.py`).
- The exact reference `h7.ews_coefficients_exact` itself.

## Reproduction
```python
"""KILL-H11 (exact fallback overflows): impl/h11 ews_coefficients_fast claims decisions IDENTICAL to
h7.ews_coefficients_exact (Thm H11.1-2).  Contexts flagged ambiguous are recomputed by _exact_ctx, whose v2 energy-
outlier test multiplies (NG - n[q]) -- a numpy int64, because n = np.diff(off) -- by the exact big-integer energy sums
on the common 2^-EW grid.  With continuous energies (EW ~ 53) the product exceeds 2^63 and WRAPS (numpy prints
'overflow encountered in scalar multiply'), so a genuine outlier is missed and lam > 0 is returned where the exact
rule gives lam = 0.  Natural trigger: continuous W, one context with a high-energy sample (an outlier for its peers),
whose CI test is ambiguous in binary64 (z at that context's exact CI boundary), so it goes through _exact_ctx."""
import math, os, sys, warnings
import numpy as np
_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_d, "impl")) and os.path.dirname(_d) != _d:
    _d = os.path.dirname(_d)
sys.path.insert(0, os.path.join(_d, "impl"))
import h7_shift_equivariant_lowprec as h7  # noqa: E402
import h11_certified_fast_decisions as h11  # noqa: E402


def ci_boundary_z(R, W, off, q):
    """binary64 z nearest to the exact CI boundary N^2 = z^2 m var of context q (exact rationals, h7 helpers)."""
    (r, ER), (w, EW) = h7._ints(R), h7._ints(W)
    e = h7._rows(r, w, ER, EW, off, np.ones(len(R), bool))[q]          # EXCLUSIVE exact sums of context q
    t = e[2] / e[1]
    N = t * e[5] - e[6]
    m = max(e[0], 2)
    var = max(t * t * e[7] - 2 * t * e[8] + e[9] - N * N / m, 0) / (m - 1)
    return math.sqrt(float(N * N / (m * var)))


rng = np.random.default_rng(1)
B, G = int(rng.choice([32, 64])), int(rng.choice([2, 4]))
off = np.r_[0, np.cumsum(np.full(B, G))]
N = int(off[-1])
R = (rng.random(N) < np.repeat(rng.uniform(0.1, 0.9, B), G)) * 1.0      # binary rewards
W = rng.uniform(0.5, 3.0, N)                                            # continuous score energies
q = int(rng.integers(B))
W[off[q]] *= float(rng.choice([4.0, 6.0, 10.0, 30.0]))                  # one high-energy sample in context q
z = ci_boundary_z(R, W, off, q)

out = h7.outlier_exact(W, off)
le, te, ge = h7.ews_coefficients_exact(R, W, off, z=z)
# (a) the mechanism, pinned: the pre-fix expression of _exact_ctx with n[q] a numpy int64, vs Python integers
(w, EW), n = h7._ints(W), np.diff(off)
Sw = np.add.reduceat(w, off[:-1]); two = n >= 2
S0, NG = int(Sw[two].sum()), int((n * two).sum())
rn, rd = (4.0).as_integer_ratio()
flips = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for g in range(off[q], off[q + 1]):
        rhs = rn * int(n[q] - 1) * (S0 - Sw[q])
        old = (NG - n[q]) * rd * (Sw[q] - w[g]) > rhs                 # pre-fix: numpy int64 product (wraps)
        new = (NG - int(n[q])) * rd * (int(Sw[q]) - int(w[g])) > rhs   # Python integers (exact)
        flips.append((g, bool(old), bool(new)))
print("outlier test, pre-fix int64 vs exact, samples of q:", flips)
assert any(o != e for _, o, e in flips) and all(e == out[g] for g, _, e in flips)
with warnings.catch_warnings(record=True) as wl:
    warnings.simplefilter("always")
    h11.STATS.update(fast=0, fallback_ctx=0, full_exact=0)
    lf, tf, gf = h11.ews_coefficients_fast(R, W, off, z=z)
bad = np.flatnonzero((lf > 0) != (le > 0))
print(f"B={B} G={G} q={q} z={z!r}: flagged contexts {h11.STATS['fallback_ctx']}; exact outliers in q: "
      f"{np.flatnonzero(out[off[q]:off[q + 1]]) + off[q]}")
print(f"lam>0 differs at samples {bad}: fast {lf[bad]}, exact {le[bad]}; guards equal: {np.array_equal(gf, ge)}")
print("numpy warnings:", sorted({str(x.message) for x in wl}))
assert np.array_equal(gf, ge)                                           # the CI guard itself agrees
if len(bad):                                                            # impl still has the bug
    assert np.all(le[bad] == 0) and np.all(lf[bad] > 0) and np.all(out[bad])
    print("impl/h11: BUG PRESENT (outlier missed -> lam > 0 instead of 0)")
else:
    print("impl/h11: FIXED (decisions now equal the exact rule on this instance)")
# the same through the public force= API (contexts redone "exactly"), at the default z:
lf2 = h11.ews_coefficients_fast(R, W, off, force=[q])[0]
le2 = h7.ews_coefficients_exact(R, W, off)[0]
print("force=[q], default z: lam>0 differs at", np.flatnonzero((lf2 > 0) != (le2 > 0)), "(empty once fixed)")
print("KILL-H11 int64 outlier overflow: reproduced")
```
