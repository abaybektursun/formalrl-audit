"""B11-K4 (wave4; FIXED at 03:58: delta_fp8 = (N+1) 2^-F, B5.TC_ARCH_FP8 updated): verify/b11_fp8.delta_fp8 ('only the <= N addends below the block maximum are truncated: Delta =
N 2^-F') is FALSE when the binary32 accumulator c is the block maximum: c itself has 23 fraction bits and is
truncated to 2^(E-F) as well (tc_formats.bfma floors |c| on the same grid), so up to N + 1 addends lose bits.
One H100fp8 block (N = 32, F = 13) on the bit-accurate engine (tc_formats.bfma, the engine mm_fp8 uses):
c = 1 + 2^-13 - 2^-23 (binary32), 32 e4m3 x e4m3 products 1.125*2^-7 * 1.75*2^-7 = 1.96875*2^-14 (= 0.984 q):
|X - d| / sum|x_i| = 32.37 * 2^-13 > Delta = 32 * 2^-13.  Correct constant: Delta = (N + 1) 2^-F (the c truncation
error is < q and q <= 2^-F A).  Impact: any certificate that feeds a binary32 C (or a previous partial sum with low bits
below 2^(E-F)) into the fp8 chain with h_acc_fp8 undershoots for K <= 32; with c = 0 at every 128-tile start (mm_fp8)
the tile-level gamma keeps slack (block 1 has <= N - 1 truncations), so the chained K = 128 bound was NOT broken here.
Exits 0 when the per-block violation reproduces."""
import math, sys
sys.path[:0] = ["/workspace/claude-work/verify"]
import numpy as np
import tc_formats as TC
import b11_fp8 as F

if __name__ == "__main__":
    N, Fb = F.FP8_ARCH["H100fp8"][:2]
    D = F.delta_fp8("H100fp8") * 2.0 ** -24
    c = np.float32(1 + 2.0 ** -13 - 2.0 ** -23)
    a, b = np.full(N, 1.125 * 2.0 ** -7), np.full(N, 1.75 * 2.0 ** -7)
    assert np.all(F.q8(a[None, :], 1, N) == a) and np.all(F.q8(b[None, :], 1, N) == b)    # e4m3 lattice points
    P = (a * b)[None, :]
    ep = (TC._exps(a, -1000) + TC._exps(b, -1000))[None, :]
    d = float(TC.bfma(P, ep, np.array([c]), Fb - 23, -100000)[0])
    X = math.fsum(list(P[0]) + [float(c)])
    A = math.fsum(list(np.abs(P[0])) + [abs(float(c))])
    r = abs(X - d) / A
    print("H100fp8 block: |X - d| / A = %.4f * 2^-F, delta_fp8 = %.4f * 2^-F, (N+1) 2^-F = %d * 2^-F"
          % (r * 2 ** Fb, D * 2 ** Fb, N + 1))
    print("REPRODUCED" if r > D else "NOT reproduced")
    sys.exit(0 if r > D else 1)
