#!/usr/bin/env python3
"""BREAK J8: 'rn(fl32(w + delta)) == rn(w)  <=>  fl32(w + delta) in cell_187(rn(w))'  (c2_engine.absorbed_closed_form).
Exit 0 == broken (reproduced).  Exhaustive over ALL 65536 (1,8,7) values f = rn(w) (w = f), with y = fl32(w + delta)
ranging over every binary32 number within +-4 ulp32 of both computed cell endpoints and of f itself, plus 64 random
interior points per f.  Ground truth: rn_1_8_7(y) == f.  Mismatches are classified.
Findings: the predicate is EXACT on every normal f EXCEPT f = +-2^-126 (all other binades, both signs, ties-to-even
endpoints and the asymmetric half gap at binade bottoms are right), and is wrong on
  (a) f = +-0: true cell is [-2^-134, 2^-134] (RNE tie at 2^-134 goes to the even 0), predicate uses {0}:
      w = 0, delta = 2^-140  -> y = 2^-140 != 0, rn(y) = 0 = rn(w): absorbed, predicate says NOT absorbed;
  (b) subnormal f (|f| < 2^-126): cell_187 uses the normal half-gap 2^(e-8) from frexp, but the (1,8,7) subnormal
      spacing is fixed at 2^-133:  w = 3*2^-132, delta = 2^-135 -> rn(y) = w (absorbed), predicate says NOT absorbed;
  (b') f = +-2^-126 (smallest normal): the binade-bottom rule halves the lower half gap to 2^-135, but the next
      value below is the subnormal 2^-126 - 2^-133, so the true lower half gap is 2^-134:
      w = 2^-126, delta = -1.5*2^-135 -> absorbed, predicate says NOT absorbed (8 mismatching pairs in the sweep);
  (c) overflow: w = 3.4e38 (> max (1,8,7) = 3.3895e38) has rn(w) = inf and rn(fl32(w + 0)) == inf, i.e. absorbed,
      but the predicate returns False (cell of inf is built from frexp(inf)).
  (d) NaN w: rn(NaN) != rn(NaN) by IEEE, predicate also False -> consistent."""
import sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, "/workspace/claude-work/verify")
import c2_engine as ce
from float_formats import rn_1_8_7


def f32_neighbours(v, k):
    """binary32 numbers v-k ulp .. v+k ulp (v already binary32)."""
    v = np.asarray(v, np.float32)
    out = [v]
    up = v.copy(); dn = v.copy()
    for _ in range(k):
        up = np.nextafter(up, np.float32(np.inf)); dn = np.nextafter(dn, np.float32(-np.inf))
        out += [up, dn]
    return np.stack(out, -1)


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    bits = np.arange(65536, dtype=np.uint32) << np.uint32(16)
    f = bits.view(np.float32)
    fin = np.isfinite(f)
    f = f[fin]                                              # finite (1,8,7) values incl. +-0 and subnormals
    lo, hi, closed = ce.cell_187(f.astype(np.float64))
    cands = [f32_neighbours(lo.astype(np.float32), 4), f32_neighbours(hi.astype(np.float32), 4), f32_neighbours(f, 4)]
    span = (hi - lo)
    cands.append((lo[:, None] + span[:, None] * rng.random((len(f), 64))).astype(np.float32))
    Y = np.concatenate(cands, axis=1)                       # (nf, K) binary32 candidates y
    W = np.repeat(f[:, None], Y.shape[1], 1).astype(np.float64)
    D = Y.astype(np.float64) - W                            # exact: delta such that fl32(w + delta) = y
    truth = rn_1_8_7(Y) == W.astype(np.float32)
    pred = ce.absorbed_closed_form(W, D)
    mism = truth != pred
    a = np.abs(f)
    cls = np.where(a == 0, "zero", np.where(a < 2.0 ** -126, "subnormal", "normal"))
    print(f"checked {Y.size} (f, y) pairs over {len(f)} finite (1,8,7) values in {time.time() - t0:.1f}s")
    for c in ("normal", "subnormal", "zero"):
        sel = cls == c
        print(f"   {c:9s}: f values {sel.sum():6d}, mismatching pairs {int(mism[sel].sum()):7d}, "
              f"f values with >=1 mismatch {int(mism[sel].any(1).sum())}")
    # explicit minimal witnesses
    wit = [(0.0, 2.0 ** -140), (3 * 2.0 ** -132, 2.0 ** -135), (2.0 ** -126, -1.5 * 2.0 ** -135)]
    for w, dlt in wit:
        y = np.float32(w + dlt)
        tr = bool(rn_1_8_7(y) == rn_1_8_7(np.float64(w)))
        pr = bool(ce.absorbed_closed_form(np.float64(w), np.float64(dlt)))
        print(f"   witness w={w!r}, delta={dlt!r}: rn(fl32(w+delta)) == rn(w) is {tr}; predicate says {pr}")
    # inf / nan behaviour (report only)
    for w, dlt in [(3.4e38, 0.0), (np.inf, 1.0), (np.nan, 0.0)]:
        with np.errstate(all="ignore"):
            y = np.float32(w + dlt)
            tr = bool(rn_1_8_7(y) == rn_1_8_7(np.float64(w)))
            pr = bool(ce.absorbed_closed_form(np.float64(w), np.float64(dlt)))
        print(f"   edge w={w!r}, delta={dlt!r}: truth {tr}, predicate {pr}{'  MISMATCH' if tr != pr else ''}")
    normal_ok = not mism[cls == "normal"].any()
    broken = mism.any()
    print(f"J8 broken: {bool(broken)} (normal range exact: {bool(normal_ok)})  ({time.time() - t0:.1f}s)")
    return 0 if broken else 1


if __name__ == "__main__":
    sys.exit(main())
