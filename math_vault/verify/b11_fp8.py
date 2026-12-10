"""B11: e4m3 operand quantiser with power-of-two block scales, fp8 tensor-core block-FMA engine (truncating, F
fractional alignment bits, promotion per 128-long K-tile), the fp8 Lemma-T constants, the mixed-level S_R stage bound
(Lemma R8) and the roofline gain model.  Used by verify/test_thm_b11_fp8_polar_certificates.py.

Arithmetic (reuses verify/tc_formats.bfma, bit-accurate block FMA): products of two e4m3 numbers (4-bit significands)
are exact; per block of N products: E = max exponent, every addend truncated to 2^(E-F), sum normalised RZ to binary32.
Block scales are powers of two, so they factor out of every K-tile exactly (DeepGEMM UE8M0 / MX E8M0 recipes).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tc_formats as TC  # noqa: E402

U8, U187, U32 = 2.0 ** -4, 2.0 ** -8, 2.0 ** -24
E4M3_MAX = 448.0
# fp8 (e4m3/e5m2 in, fp32 out) block-FMA parameters: (N products per block, F alignment bits, p_out output fraction
# bits).  H100/H200 QGMMA: T-FDPA L = 32, F = 13, accumulator E8M13 (MMA-Sim arXiv:2511.10909; DeepSeek-V3 "~14 bits");
# B200 tcgen05 / MXFP8 ST-FDPA: L = 32, F = 25, RZ binary32 (scale exponents added to product exponents).
FP8_ARCH = {"H100fp8": (32, 13, 13), "B200fp8": (32, 25, 23)}


def delta_fp8(arch):
    """Proven per-block constant (units of 2^-24), valid for ANY incoming accumulator c (binary32 or E8M13).
    F < 23 and F + 2 + ceil(log2(N + 1)) <= 24 (products of e4m3 significands lie in [1, 4)): every addend loses < q =
    2^(E-F) <= 2^-F A.  Binary32 output: the aligned sum fits in 24 bits (exact normalisation) but c (23 fraction bits)
    is truncated too -> <= N + 1 truncations (hunter K4: N 2^-F is FALSE when c is the block maximum).  E8M13 output: c
    sits on a 2^(e_c - 13) grid (untruncated), <= N truncations plus the output truncation <= 2^-13 |S| <= 2^-13 A.
    Both: Delta = (N + 1) 2^-F.  F >= 23: THM-B9 Lemma 1 with neab = F - 23."""
    N, F, _ = FP8_ARCH[arch]
    if F < 23 and F + 2 + math.ceil(math.log2(N + 1)) <= 24:
        return (N + 1) * 2.0 ** (24 - F)
    neab = F - 23
    return max((N + 2 ** neab - 1) * 2.0 ** (24 - F), (N - 1) * 2.0 ** (23 - F) + 2.0)


def h_acc_fp8(K, arch, promote=128):
    """Lemma T index (units of 2^-24) for a length-K fp8 dot product: promoted tiles of `promote` (None = chain)."""
    N = FP8_ARCH[arch][0]
    d = delta_fp8(arch)
    if promote is None:
        return d * -(-K // N)
    return d * -(-min(K, promote) // N) + (-(-K // promote) - 1)


def gam_units(h):
    return h * U32 / (1.0 - h * U32)


# ------------------------------------------------------------------------------------------------ operands
def rn_e4m3(y):
    """Round-to-nearest-even to OCP e4m3fn (3 fraction bits, normal binade >= 2^-6, subnormal step 2^-9, max 448)."""
    y = np.asarray(y, dtype=np.float64)
    a = np.abs(y)
    e = np.maximum(np.floor(np.log2(np.where(a > 0, a, 1.0))), -6.0)
    q = np.ldexp(1.0, (e - 3).astype(np.int64))
    return np.copysign(np.minimum(np.round(a / q) * q, E4M3_MAX), y)


def q8(X, bm=128, bn=128):
    """e4m3 with one power-of-two scale 2^ceil(log2(amax/448)) per bm x bn block (no saturation). bm = bn: one lattice
    for both contraction directions; (1, 128): DeepSeek activation tiles. Returns the dequantised float64 matrix
    (exactly representable in (1,8,7): 4-bit significand, power-of-two scale)."""
    X = np.asarray(X, dtype=np.float64)
    m, n = X.shape
    pm, pn = -(-m // bm) * bm, -(-n // bn) * bn
    P = np.zeros((pm, pn))
    P[:m, :n] = X
    B = P.reshape(pm // bm, bm, pn // bn, bn)
    amax = np.abs(B).max(axis=(1, 3), keepdims=True)
    s = np.where(amax > 0, np.ldexp(1.0, np.ceil(np.log2(np.where(amax > 0, amax, 1.0) / E4M3_MAX)).astype(int)), 1.0)
    return (rn_e4m3(B / s) * s).reshape(pm, pn)[:m, :n]


# ------------------------------------------------------------------------------------------------ engine
def mm_fp8(A, B, arch="B200fp8", promote=128, quant=True):
    """C = A B on the fp8 tensor-core model: operands e4m3 (q8, 128 x 128 blocks) unless quant=False (already on the
    lattice), exact products, truncating block FMA (N, F) chained inside each K-tile of `promote` (None = whole K),
    tiles added round-to-nearest in binary32 (DeepGEMM promotion).  Returns float32."""
    N, F, p_out = FP8_ARCH[arch]
    A = q8(A) if quant else np.asarray(A, np.float64)
    B = q8(B) if quant else np.asarray(B, np.float64)
    M, K = A.shape
    ea, eb = TC._exps(A, -1000), TC._exps(B, -1000)
    T = K if promote is None else promote
    D = np.zeros((M, B.shape[1]), np.float32)
    for t0 in range(0, K, T):
        d = np.zeros_like(D)
        for k0 in range(t0, min(t0 + T, K), N):
            k1 = min(k0 + N, t0 + T, K)
            P = A[:, None, k0:k1] * B[k0:k1].T[None]
            d = TC.bfma(P, ea[:, None, k0:k1] + eb[k0:k1].T[None], d, F - 23, -900)    # finite ELIM: zero-safe
            if p_out < 23:                                  # RZ to p_out fraction bits (E8M13 accumulator; RZ nests)
                g = np.ldexp(1.0, np.maximum(TC._exps(d.astype(np.float64), -126), -126) - p_out)
                d = (np.trunc(d.astype(np.float64) / g) * g).astype(np.float32)
        D = (D + d).astype(np.float32)
    return D


# ------------------------------------------------------------------------------------------------ Lemma R8
def sr8_bound(g, c0, l, m, ups_x, ups_r, ups_m, gam_a, gam_r, gam_c, alpha_a2=None, alpha_c=None, ups_xc=0.0,
              alpha_r2=None):
    """Mixed-level S_R stage (THM-B11 Lemma R8). sigma(X) in [l, 1]; operand levels ups_* = omega u_fmt for the iterate
    X~ (Gram + axpy lattice), R, M, and an optional re-quantisation of X~ in the contraction (ups_xc); accumulator
    constants gam_* = gam(h_acc(K)) of the Gram (K = n), R^2 and contraction (K = m); alpha_a2 >= rho(|X~||X~|^T)/u'^2
    (worst case m), alpha_c >= || |M~||X~| || / (||M~|| u') (worst case m), alpha_r2 >= rho(|R~|^2)/||R~||^2 (worst
    case m); calibrated mode: alpha_* = 1.  Returns (pre, post, first_order)."""
    g0, g1, g2 = (float(v) for v in g)
    alpha_a2 = m if alpha_a2 is None else alpha_a2
    alpha_c = m if alpha_c is None else alpha_c
    alpha_r2 = m if alpha_r2 is None else alpha_r2
    lp, up = l - ups_x, 1.0 + ups_x
    ylo, yhi = max(lp, 0.0) ** 2, up * up
    r = max(abs(ylo - c0), abs(yhi - c0))
    zs = [ylo - c0, yhi - c0] + ([-g1 / (2 * g2)] if g2 and ylo - c0 < -g1 / (2 * g2) < yhi - c0 else [])
    supM = max(abs(g1 * z + g2 * z * z) for z in zs)
    th = gam_a * alpha_a2 * up * up + U32 * (r + gam_a * alpha_a2 * up * up)      # ||R^ - R||
    e_r = ups_r * (r + th) + th
    e2 = 2 * r * e_r + e_r ** 2 + gam_r * alpha_r2 * ((1 + ups_r) * (r + th)) ** 2
    g2c = 2 * U32 / (1 - 2 * U32)
    e_m = abs(g1) * th + abs(g2) * e2 + g2c * math.sqrt(m) * (abs(g1) * (r + th) + abs(g2) * (r * r + e2))
    Mh = (supM + e_m) * (1 + ups_m)                                                 # >= ||Q_M(M^)||
    post = (e_m + ups_m * (supM + e_m)) * up + Mh * ups_xc * up \
        + gam_c * alpha_c * Mh * (1 + ups_xc) * up + g2c * math.sqrt(m) * (abs(g0) * up + Mh * up * 1.01)
    first = up * (ups_m * supM + ups_xc * supM + abs(g1) * gam_a * alpha_a2 + 2 * abs(g2) * ups_r * r * r)
    return ups_x, post * (1 + 1e-9), first


def poly_range(g, c0, lo, hi):
    """(min, max) of p(x) = x h(x^2), h(y) = g0 + g1 (y - c0) + g2 (y - c0)^2 on [lo, hi] (endpoints + critical points)."""
    g0, g1, g2 = (float(v) for v in g)
    c = [g0 - g1 * c0 + g2 * c0 * c0, g1 - 2 * g2 * c0, g2]                       # x (c1 + c3 x^2 + c5 x^4)
    ts = np.roots([5 * c[2], 3 * c[1], c[0]] if c[2] else [3 * c[1], c[0]])     # p'(x) = 0 in t = x^2
    xs = [lo, hi] + [math.sqrt(t.real) for t in ts if abs(t.imag) < 1e-12 and t.real > 0 and lo < math.sqrt(t.real) < hi]
    v = [x * (c[0] + c[1] * x * x + c[2] * x ** 4) for x in xs]
    return min(v), max(v)


def certify_chain(stages, rho0, m, levels):
    """Propagate certified intervals [lo, hi] through S_R stages; levels[t] = kwargs of sr8_bound (minus g, c0, l, m).
    Inputs are rescaled to top 1 (scale invariance).  Returns (eps or None, [(lo, hi)])."""
    lo, out = float(rho0), []
    for t, (g0, g1, g2, c0) in enumerate(stages):
        pre, post, _ = sr8_bound((g0, g1, g2), c0, lo, m, **levels[t])
        if lo - pre <= 0:
            return None, out
        a, _ = poly_range((g0, g1, g2), c0, lo - pre, 1 + pre)
        _, b = poly_range((g0, g1, g2), c0, 0.0, 1 + pre)
        a, b = a - post, b + post
        if a <= 0:
            return None, out
        out.append((a, b))
        lo = a / b
    a, b = out[-1]
    s = 2.0 / (a + b)
    return max(1 - a * s, b * s - 1), out


# ------------------------------------------------------------------------------------------------ gain model
HW = {"H100": (989e12, 1979e12, 3.35e12), "B200": (2250e12, 4500e12, 8.0e12)}   # bf16 / fp8 dense FLOP/s, HBM B/s


def rect_gemm_time(m, n, hw="B200", fp8=False):
    """Roofline time of one m x m x n engine contraction: 2 m^2 n FLOPs; bytes = 2 operand reads (m n each, 2 or 1
    byte) + binary32 m x m output; fp8 adds the quantisation pass (read binary32 m n, write 1 byte + 1/128^2 scales)."""
    f16, f8, bw = HW[hw]
    ob = 1 if fp8 else 2
    t = max(2.0 * m * m * n / (f8 if fp8 else f16), (2 * m * n * ob + 4 * m * m) / bw)
    return t + ((4 + 1) * m * n / bw if fp8 else 2 * m * n / bw)   # (1,8,7) path also rounds X once (read 4 -> write 2)
