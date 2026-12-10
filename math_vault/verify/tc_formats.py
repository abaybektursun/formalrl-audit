"""Bit-accurate NVIDIA tensor-core (TC) inner-product model: (1,8,7)/bf16 (or fp16) operands, binary32 output.

Model (Khattak-Mikaitis, "Accurate models of NVIDIA tensor cores", arXiv:2512.07004, Table tab:nf, made precise by
the authors' MATLAB toolbox models/tools/Generic_BFMA_TC.m + GEMM.m; this file reproduces the published GPU test
vectors bit for bit, see verify/tc_piece_model.py):
  d_ij = chain of block FMAs over K:  d <- BFMA(d; p_1..p_n), (p_{n+1}..p_{2n}), ...    n = N_FMA, last block short
  BFMA(c; p_1..p_n):
    p = a b exact and UNnormalised: p = s_a s_b 2^(e_a+e_b), s in [1,2) (input exponents clamped at emin_in),
    e_c = exponent of c (binary32, subnormal -> -126); zero products and c = 0 take no part,
    E = max(e_p, e_c, ELIM),  F = 23 + neab,  q = 2^(E-F),
    t = sgn(x) q floor(|x|/q)       every aligned addend TRUNCATED in sign-magnitude, no sticky bit,
    d = RZ_binary32(sum t)          exact sum, normalisation TRUNCATES (subnormal grid 2^-149; |.| >= 2^128 -> inf).
Architectures (bf16/fp16 in, fp32 out):  V100 n=4 neab=0 no ELIM (fp16 only on silicon; with bf16 operands this is
the same datapath, a model);  A100 = A2/A30/L40S/Ada n=8 neab=1 ELIM=-132;  H100 = H200/B200/RTX PRO 6000 n=16
neab=2 ELIM=-133.

Proven error constants (B9, sent to the coordinator): for one block with addends x_i (c included), X = sum x_i,
A = sum |x_i|, all operands |.| < 2, no overflow:
    |X - d| <= DELTA[arch] * A + ETA_BLOCK,      and for x_i >= 0:   X - DELTA*X - ETA_BLOCK <= d <= X,
    DELTA = max((n + 2^neab - 1) 2^-F, (n-1) 2^-(F+1) + 2^-23) = 8, 9, 9.5 units of 2^-24 (V100, A100, H100),
    ETA_BLOCK = n 2^-F 2^-126 + 2^-149 = 5 * 2^-149.
A K-term chain (B = ceil(K/n) blocks):  |fl - exact| <= gamma_tc(K) sum|p_k| + B ETA (1+DELTA)^B,
    gamma_tc(K) = (1 + DELTA)^B - 1 <= B DELTA / (1 - B DELTA);   nonneg: exact (1-DELTA)^B - B ETA <= fl <= exact.
Drop-in for gamma_h-style certificates: unit u := DELTA[arch], height h := ceil(K / N_FMA) (NOT a tile-tree height).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from float_formats import rn_1_8_7  # noqa: E402  (same operand rounding as float_formats.matmul_1_8_7_acc32)

ARCH = {"V100": (4, 0, -300), "A100": (8, 1, -132), "H100": (16, 2, -133)}  # (N_FMA, neab, ELIM); -300 = none
ALIASES = {"A2": "A100", "A30": "A100", "L40S": "A100", "Ada": "A100",
           "H200": "H100", "B200": "H100", "RTXPRO6000": "H100"}
DELTA_UNITS = {"V100": 8.0, "A100": 9.0, "H100": 9.5}         # per-block constant / 2^-24 (proof in B9 notes)
DELTA = {k: v * 2.0 ** -24 for k, v in DELTA_UNITS.items()}
ETA_BLOCK = 5.0 * 2.0 ** -149                                  # absolute per-block term (|operands| < 2)
EMIN_IN = {"bf16": -126, "fp16": -14}
_ZERO = -10000                                                 # exponent sentinel of a zero addend
_CHUNK = 1 << 21                                               # elements per (rows x N x n) work array


def arch_params(arch):
    """(canonical name, N_FMA, neab, ELIM) of an architecture name."""
    name = ALIASES.get(arch, arch)
    if name not in ARCH:
        raise ValueError(f"unknown arch {arch!r}; use one of {sorted(ARCH) + sorted(ALIASES)}")
    return (name,) + ARCH[name]


def n_blocks(K, arch="A100"):
    return -(-int(K) // arch_params(arch)[1])


def gamma_tc(K, arch="A100"):
    """Two-sided componentwise constant of a K-term TC chain: (1+DELTA)^B - 1, rounded upward."""
    name = arch_params(arch)[0]
    B = n_blocks(K, arch)
    return float(np.nextafter(math.expm1(B * math.log1p(DELTA[name])) * (1 + 1e-15), math.inf))


def lower_factor_tc(K, arch="A100"):
    """Nonnegative addends: fl >= lower_factor_tc(K) * exact - B*ETA_BLOCK; rounded downward."""
    name = arch_params(arch)[0]
    B = n_blocks(K, arch)
    return float(np.nextafter(math.exp(B * math.log1p(-DELTA[name])) * (1 - 1e-15), -math.inf))


def _exps(x, emin):
    """floor(log2|x|) clamped below at emin (subnormal inputs); zeros -> sentinel."""
    _, e = np.frexp(x)
    return np.where(x == 0, _ZERO, np.maximum(e.astype(np.int64) - 1, emin))


def rz32(v):
    """Exact float64 -> binary32 rounded toward zero (subnormals kept); |v| >= 2^128 -> +-inf."""
    v = np.asarray(v, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        f = v.astype(np.float32)
        f = np.where(np.abs(f.astype(np.float64)) > np.abs(v), np.nextafter(f, np.float32(0)), f)
        return np.where(np.abs(v) >= 2.0 ** 128, np.copysign(np.inf, v), f).astype(np.float32)


def bfma(P, ep, c, neab, elim):
    """One block FMA, vectorised over leading axes. P (..., n) exact products (float64, zeros allowed),
    ep (..., n) their unnormalised exponents e_a + e_b, c (...) binary32 accumulator. Returns binary32."""
    F = 23 + neab
    c64 = np.asarray(c, dtype=np.float32).astype(np.float64)
    E = np.maximum(np.maximum(ep.max(axis=-1), _exps(c64, -126)), elim)
    sc = np.ldexp(1.0, F - E)                                  # 1/q, exact power of two
    with np.errstate(invalid="ignore"):
        S = np.copysign(np.floor(np.abs(P) * sc[..., None]), P).sum(axis=-1)
        S = S + np.copysign(np.floor(np.abs(c64) * sc), c64)   # every |term| < 2^28: the sum is exact
        d = rz32(S / sc)
    return np.where(np.isfinite(c64), d, np.asarray(c, dtype=np.float32))


def _operands(a, b, in_fmt):
    if in_fmt == "bf16":
        A, B = rn_1_8_7(a), rn_1_8_7(b)
    elif in_fmt == "fp16":
        A, B = np.asarray(a, dtype=np.float16), np.asarray(b, dtype=np.float16)
    else:
        raise ValueError("in_fmt must be 'bf16' or 'fp16'")
    return np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64), EMIN_IN[in_fmt]


def matmul_tc(a, b, arch="A100", c=None, in_fmt="bf16"):
    """D = A B (+ C) on the tensor-core model. a (M,K), b (K,N); operands are rounded RNE to (1,8,7) exactly as in
    float_formats.matmul_1_8_7_acc32 (in_fmt='bf16') or cast to binary16 (in_fmt='fp16'); C binary32 (default 0).
    The K-loop is one accumulator chain (what a tensor-core GEMM does across K-tiles, no split-K). Returns float32."""
    _, n, neab, elim = arch_params(arch)
    A, B, emin = _operands(a, b, in_fmt)
    M, K = A.shape
    N = B.shape[1]
    ea, eb = _exps(A, emin), _exps(B, emin)
    D = np.zeros((M, N), np.float32) if c is None else np.array(np.broadcast_to(c, (M, N)), dtype=np.float32)
    rows = max(1, _CHUNK // max(1, N * n))
    for r0 in range(0, M, rows):
        Ar, er, d = A[r0:r0 + rows], ea[r0:r0 + rows], D[r0:r0 + rows]
        for k0 in range(0, K, n):
            Bk = B[k0:k0 + n].T                                 # (N, nk)
            P = Ar[:, None, k0:k0 + n] * Bk[None]               # exact: 8x8 (or 11x11) significand bits
            ep = er[:, None, k0:k0 + n] + eb[k0:k0 + n].T[None]
            d = bfma(P, ep, d, neab, elim)
        D[r0:r0 + rows] = d
    return D


tc_matmul = matmul_tc                                          # alias used by the B9 certificate worker


def rn_acc(a, b, c=None, in_fmt="bf16"):
    """RN reference model: the same operands and exact products, recursive binary32 round-to-nearest accumulation
    d <- fl(d + p_k) in natural K order (error <= gamma_{K-1}(2^-24) sum|p_k|)."""
    A, B, _ = _operands(a, b, in_fmt)
    A, B = A.astype(np.float32), B.astype(np.float32)          # products of two bf16/fp16 are exact in binary32
    M, K = A.shape
    d = np.zeros((M, B.shape[1]), np.float32) if c is None else np.array(c, dtype=np.float32)
    for k in range(K):
        d = (d + A[:, k:k + 1] * B[k:k + 1, :]).astype(np.float32)
    return d


def exact_dot(a, b, c=None, in_fmt="bf16"):
    """Exact (correctly rounded binary64, via math.fsum) A B (+ C) for the same operands; reference for bounds."""
    A, B, _ = _operands(a, b, in_fmt)
    C = np.zeros((A.shape[0], B.shape[1])) if c is None else np.broadcast_to(np.asarray(c, np.float64),
                                                                            (A.shape[0], B.shape[1]))
    out = np.empty((A.shape[0], B.shape[1]))
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            out[i, j] = math.fsum(list(A[i] * B[:, j]) + [float(C[i, j])])
    return out
