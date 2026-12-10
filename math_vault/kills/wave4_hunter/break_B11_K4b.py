"""B11-K4b (wave4; FIXED at 04:02 by fp8-model -- kept as a regression check): verify/b11_fp8.mm_fp8 (the fp8 tensor-core model the THM-B11 certificates are checked against)
returns NaN (a) for any 32-product block whose products are all zero when the incoming accumulator is 0, e.g. the first
block of every 128-tile: an all-zero 32-segment of a row (padding, pruning, or the normal effect of e4m3 block scaling,
where entries below ~amax/2^19 of their 128 x 128 block quantise to 0).  Cause: mm_fp8 passes ELIM = -100000 to
tc_formats.bfma; with every exponent at the zero sentinel, E = -10000 and sc = 2^(F - E) = inf, and 0 * inf = NaN;
(b) H100fp8 only: the E8M13 RZ step divides d = 0 by g = 2^(-10000 - 13) = 0 (0/0 = NaN) for ANY zero partial sum.
Hardware returns 0.  Consequence: B5.certified_nu(G, acc="tc_*fp8", engine=mm_fp8, operand="fp8") = NaN (no
certificate) for such G, and Lemma-T checks that take max() over NaN (Python max(0, nan) = 0) pass silently.
With a zero-safe engine (elim -900 so 2^(F - E) stays finite for F = 25, g clamped) the same certificates hold.  Exits 0 when the NaN reproduces."""
import os, sys
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = ["/workspace/claude-work/verify", "/workspace/claude-work/impl"]
import warnings
import numpy as np
import b11_fp8 as F
import b5_certified_spectral_brackets as B5
import tc_formats as TC
warnings.simplefilter("ignore")

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    A = rng.standard_normal((2, 64)); A[0, :32] = 0.0            # row 0: first 32-block all zero
    B = rng.standard_normal((64, 2))
    hits = 0
    for arch in F.FP8_ARCH:
        C = F.mm_fp8(A, B, arch, 128)
        print("%s mm_fp8 row 0 = %s (exact %s)" % (arch, C[0], (F.q8(A) @ F.q8(B))[0].astype(np.float32)))
        hits += bool(np.isnan(C).any())
    # outlier-heavy G (one large entry per 128 x 128 block): small entries quantise to 0 in e4m3 -> zero blocks
    G = 1e-7 * rng.standard_normal((8, 256)); G[0, 5] = G[3, 200] = 1.0
    s1 = float(np.linalg.norm(G.astype(np.float32).astype(np.float64), 2))
    for arch in F.FP8_ARCH:
        nu = B5.certified_nu(G, J=2, acc="tc_" + arch, engine=lambda a, b: F.mm_fp8(a, b, arch, 128), operand="fp8")
        print("%s certified_nu = %r  sigma_1 = %.6g" % (arch, nu, s1))
        hits += bool(np.isnan(nu))
    def mm_fixed(A, B, arch, promote=128):                      # same model, zero-safe (elim -900, g > 0)
        N, Fb, p_out = F.FP8_ARCH[arch]
        A, B = F.q8(A), F.q8(B)
        ea, eb = TC._exps(A, -1000), TC._exps(B, -1000)
        D = np.zeros((A.shape[0], B.shape[1]), np.float32)
        for t0 in range(0, A.shape[1], promote):
            d = np.zeros_like(D)
            for k0 in range(t0, min(t0 + promote, A.shape[1]), N):
                k1 = min(k0 + N, t0 + promote, A.shape[1])
                d = TC.bfma(A[:, None, k0:k1] * B[k0:k1].T[None], ea[:, None, k0:k1] + eb[k0:k1].T[None], d, Fb - 23, -900)
                if p_out < 23:
                    g = np.ldexp(1.0, np.maximum(TC._exps(d.astype(np.float64), -126), -126) - p_out)
                    d = (np.trunc(d.astype(np.float64) / g) * g).astype(np.float32)
            D = (D + d).astype(np.float32)
        return D
    for arch in F.FP8_ARCH:
        print("  zero-safe engine: %s row 0 = %s" % (arch, mm_fixed(A, B, arch)[0]))
        nu = B5.certified_nu(G, J=2, acc="tc_" + arch, engine=lambda a, b: mm_fixed(a, b, arch), operand="fp8")
        print("  zero-safe engine: %s certified_nu = %.6g >= sigma_1: %s" % (arch, nu, nu >= s1))
    print("REPRODUCED (%d NaN results)" % hits if hits else "NOT reproduced")
    sys.exit(0 if hits else 1)
