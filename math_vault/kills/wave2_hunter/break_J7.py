#!/usr/bin/env python3
"""BREAK J7 (non-divisible d): '|Z_SAA - What rn(X)| <= gamma_(d/16+15) |What||rn X| for every d, including d not a
multiple of 16 after zero padding' (c2_engine.forward_saa; c2_engine.c_saa(d) was gamma(d // 16 + 15); now fixed to ceil).
Exit 0 == broken (reproduced).
After padding d = 16B + r (0 < r < 16) to d' = 16(B+1), a product in block 0 passes through 15 in-block adds,
1 scale multiply and B outer adds = B + 16 roundings, but gamma_(d//16 + 15) = gamma_(B+15) and
gamma_(d/16+15) = gamma_(B + r/16 + 15) count fewer.  Minimal instance d = 17 (B' = 2 blocks), all roundings
driven to ~u32 in the same direction (numpy's GEMM path accumulates k sequentially -- probed below):
  block 0: x = [1, 9 x (191/128)2^-23, 6 x (255/256)2^-24], codes 1, scale 135/128
     (each 191/128*2^-23 term advances the binary32 sum by 1 ulp while losing 0.492 ulp; each 255/256*2^-24 term is
      absorbed; T0 = 1 + 9*2^-23, and 135/128 * T0 = 135/128 + 9.4921875*2^-23 rounds DOWN by 0.492 ulp)
  block 1: x_17 = (255/256)2^-24, code 1, scale 1 (absorbed by the outer add).
Measured: err/(|What||rnX|) = 16.7 u32 > gamma_16.0625 and > gamma_16 = c_saa(17); < gamma_17 = c_saa(32).
VERDICT: the bound holds only with B = ceil(d/16) (i.e. c_saa applied to the PADDED width)."""
import sys, time
from fractions import Fraction as Fr
import numpy as np
sys.path.insert(0, "/workspace/claude-work/verify")
import c2_engine as ce
from float_formats import rn_1_8_7, matmul_1_8_7_acc32 as mm

U32 = Fr(1, 2 ** 24)


def gam(n):
    n = Fr(n)
    return n * U32 / (1 - n * U32)


def main():
    t0 = time.time()
    # --- probe: numpy's GEMM path sums k sequentially (big term first absorbs everything)
    sm = np.float32(255 / 256 * 2.0 ** -24)
    xp = np.full((2, 8, 16), sm, np.float32); xp[..., 0] = 1
    seq = np.all(mm(xp, np.ones((2, 16, 8), np.float32)) == 1)
    print("GEMM path accumulates sequentially (probe):", bool(seq))
    Nr, M, d = 4, 4, 17
    x = np.zeros(d)
    x[0] = 1.0
    x[1:10] = (191 / 128) * 2.0 ** -23
    x[10:16] = (255 / 256) * 2.0 ** -24
    x[16] = (255 / 256) * 2.0 ** -24
    assert np.array_equal(rn_1_8_7(x).astype(np.float64), x)
    X = np.tile(x, (Nr, 1)).astype(np.float32)
    C = np.ones((M, d), np.float32)
    Sc = np.tile(np.array([135 / 128, 1.0], np.float32), (M, 1))
    assert np.array_equal(rn_1_8_7(Sc), Sc)
    Xp, Cp = ce.pad_to_block(X), ce.pad_to_block(C)
    Z = ce.forward_saa(Xp, Cp, Sc)
    # exact reference with Fractions
    Wh = [Fr(135, 128)] * 16 + [Fr(1)]
    xs = [Fr(float(v)) for v in x]
    exact = sum(w * v for w, v in zip(Wh, xs))
    absum = sum(abs(w) * abs(v) for w, v in zip(Wh, xs))
    zc = Fr(float(Z[0, 0]))
    assert np.all(Z == Z[0, 0])
    ratio = abs(zc - exact) / absum
    print(f"d={d} (padded to {Xp.shape[1]}): Z_SAA = {float(zc)!r}, exact = {float(exact)!r}")
    print(f"   err/(|What||rnX|) = {float(ratio / U32):.4f} u32")
    rows = [("gamma_(d/16+15) real   = gamma_16.0625", gam(Fr(17, 16) + 15)),
            ("gamma_(d//16+15) = c_saa(17) = gamma_16", gam(16)),
            ("gamma_(ceil(d/16)+15) = c_saa(32) = gamma_17", gam(17))]
    viol = []
    for name, g in rows:
        v = ratio > g
        viol.append(v)
        print(f"   {name}: {float(g / U32):.4f} u32  -> {'VIOLATED' if v else 'holds'}")
    assert abs(float(ce.c_saa(17)) - float(gam(17))) < 1e-20   # library fixed to the padded width after this kill
    broken = seq and viol[0] and viol[1] and not viol[2]
    print(f"J7 broken (floor/real d/16): {broken}; padded-width bound survives: {not viol[2]}  ({time.time() - t0:.2f}s)")
    return 0 if broken else 1


if __name__ == "__main__":
    sys.exit(main())
