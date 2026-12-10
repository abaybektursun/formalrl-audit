# KILL-H7 (midpoint thresholds): the codebase's (1,8,7) store rounds twice, so midpoint decisions are not exact for binary64 data

*Status:* written by the coord-3 adversarial counterexample hunter `cx4` (wave 4), 2026-12-03.
*Resolution (latest):* the H7 pipeline now stores every binary64 quantity through `rn7` by default (`correct=True`). `correct=False` restores e1's store, bit-identical to e9/e5. The band is stated exactly in PART_H7: (m, m + ulp32(m)/2] for '>' midpoints and [m - ulp32(m)/2, m) for '<'. h7's regression test is `test_h7_regression_kill_midpoint_double_rounding`. cx4 pins both contracts in `test_h7_c0_is_impl_e9_bitwise` (correct=False, band input) and `test_h7_correct_store_differs_from_e1_only_by_rounding_direction`.
*Resolution (first):* after this report, h7 scoped claim (2) in the impl docstring to a CORRECTLY rounded store (binary32 inputs, or the new `rn7` = round-to-odd to binary32, then RNE). `midpoint()` now documents the flipped band. cx4 verified `rn7` against an exact-rational RNE oracle, including subnormals and overflow (`test_h7_rn7_correctly_rounded_and_midpoints_tie_safe`). The script below still reproduces the double rounding of the codebase's default store `fmt_ops('e7'|'f7')` = `rn_1_8_7`, which is what every e1/e5/e9 path uses.
The reproduction script exits 0 in about 0.1 s.

## False statement
`impl/h7_shift_equivariant_lowprec.py`, claim (2): "MIDPOINTS: tie-consistent rounding-cell boundaries of the storage
grid: a decision on a value rounded into the grid equals the decision on the unrounded value, ties included".
`midpoint()` docstring: "RN(y) > m <=> y > m for EVERY real y". The shipped constants are SPLIT_F7, CLIP_HI_F7,
LOG_CBAR_F7, TRUNC_GUARD_F7 and SIGMA2_MAX_F7.

## Counterexample
Take y = m (1 + 2^-40). This is a binary64 value strictly above each shipped midpoint. Under the codebase's storage map
(`impl/e1 fmt_ops('e7'|'f7')[0]` = `rn_1_8_7`, the same function as `verify/float_formats.py`):

| constant | m | store(y) | y > m | store(y) > m |
|---|---|---|---|---|
| SPLIT_F7 | 0.501953125 | 0.5 | True | **False** |
| CLIP_HI_F7 | 0.18212890625 | 0.181640625 | True | **False** |
| LOG_CBAR_F7 | 0.689453125 | 0.6875 | True | **False** |
| TRUNC_GUARD_F7 | 0.0499267578125 | 0.0498046875 | True | **False** |
| SIGMA2_MAX_F7 | 0.3564453125 | 0.35546875 | True | **False** |

Realistic instance: a binary64 reward-model score R = 0.501953128 sits above the v2.1 split midpoint, but its stored
copy is 0.5.

## Mechanism
`rn_1_8_7` first casts binary64 to binary32. Every (1,8,7) midpoint has 9 significant bits, so it is a binary32 number.
Every binary64 y in (m, m (1 + 2^-25)] therefore becomes exactly m in binary32. That is a tie in the second rounding, and
round-half-even resolves it toward the even neighbour. The midpoints are chosen so that the even neighbour is the lower
one ("RN(m) < m"). So the band just above m is stored below m. Tie-consistency holds for a single correct rounding, not
for this double rounding.

## What survives
- Tie-consistency for binary32 inputs, which is exactly what `test_h7_midpoint_constants_tie_consistent_exhaustive`
  checks (2^17 binary32 neighbours of each m). It also holds for any input that is correctly rounded to (1,8,7) in one
  step.
- The exact decision functions (`clip_flags`, `gate_select`, `trunc_flags`, `stale_guard`, `outlier_exact`,
  `ci_guard_exact`) never round the decision variable, so they are not affected. `clip_flags` matched the exact
  rational decision on 20 000 near-threshold F7 inputs in all three formats.
- Fix: take midpoint decisions on the binary32 value (cast first, then compare), or store with a single correct
  rounding from binary64. Alternatively, state the claim for binary32 inputs only.

## Reproduction (self-contained apart from the attacked `impl/` module; exits 0)
Source copy: `scratch/coord-3/wave4/cx/kill_scripts/kill_h7_midpoint_double_rounding.py`.

```python
"""KILL-H7 (midpoint thresholds): impl/h7_shift_equivariant_lowprec.py claims "(2) MIDPOINTS: tie-consistent
rounding-cell boundaries of the storage grid: a decision on a value rounded into the grid equals the decision on the
unrounded value, ties included", and midpoint() promises "RN(y) > m <=> y > m for EVERY real y".  The storage map of
the codebase (impl/e1 fmt_ops store for 'e7' / 'f7' = rn_1_8_7, which casts binary64 -> binary32 first) rounds TWICE.
A binary64 value y with m < y <= m (1 + 2^-25) becomes exactly m in binary32 (a tie), and round-half-even then sends it
DOWN.  So store(y) > m is False while y > m is True, for every shipped F7 midpoint constant.
The property holds for binary32 inputs (single rounding), which is all the H7 test checks (2^17 binary32 neighbours)."""
import os
import sys

import numpy as np

_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_d, "impl")) and os.path.dirname(_d) != _d:
    _d = os.path.dirname(_d)
sys.path.insert(0, os.path.join(_d, "impl") if os.path.isdir(os.path.join(_d, "impl")) else "/workspace/claude-work/impl")
import h7_shift_equivariant_lowprec as H7  # noqa: E402
from e1_unbiased_baselines_shrinkage_tilt import fmt_ops  # noqa: E402

store = fmt_ops("e7")[0]                                        # = fmt_ops("f7")[0]: (1,8,7) storage of binary64 data
consts = {"SPLIT_F7": H7.SPLIT_F7, "CLIP_HI_F7": H7.CLIP_HI_F7, "LOG_CBAR_F7": H7.LOG_CBAR_F7,
          "TRUNC_GUARD_F7": H7.TRUNC_GUARD_F7, "SIGMA2_MAX_F7": H7.SIGMA2_MAX_F7}
for name, m in consts.items():
    m32 = np.float32(m)                                          # m has 9 bits: exact in binary32 (single rounding below)
    lo_ = float(store(np.array([np.nextafter(m32, np.float32(0))], np.float64))[0])
    hi_ = float(store(np.array([np.nextafter(m32, np.float32(1))], np.float64))[0])
    assert lo_ < m < hi_ and float(store(np.array([m]))[0]) == lo_   # m = tie-safe '>' midpoint of two F7 neighbours
    y = m * (1 + 2.0 ** -40)                                     # binary64, strictly above m
    s = float(store(np.array([y]))[0])
    print(f"{name:15s} m = {m!r:16}: y = m(1 + 2^-40) > m is {y > m};  store(y) = {s!r} > m is {s > m}")
    assert y > m and not s > m
    # the failing band is (m, m (1 + 2^-25)]; from 2^-24 on the stored value is above m again
    assert not float(store(np.array([m * (1 + 2.0 ** -26)]))[0]) > m
    assert float(store(np.array([m * (1 + 2.0 ** -23)]))[0]) > m
    # single rounding (binary32 input) is tie-consistent, as the H7 test asserts
    y32 = float(np.nextafter(np.float32(m), np.float32(1)))
    assert float(store(np.array([y32]))[0]) > m
# a realistic instance: a reward-model score in binary64 just above the v2.1 split midpoint
R = np.array([0.501953125 + 3e-9])
print(f"reward {R[0]!r} > SPLIT_F7: {R[0] > H7.SPLIT_F7};  stored {float(store(R)[0])!r} > SPLIT_F7: "
      f"{float(store(R)[0]) > H7.SPLIT_F7}")
assert R[0] > H7.SPLIT_F7 and not float(store(R)[0]) > H7.SPLIT_F7
print("KILL-H7 midpoint double rounding: reproduced")
```
