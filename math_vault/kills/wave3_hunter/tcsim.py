"""Minimal bit-accurate truncating block-FMA matrix-engine simulator (hunter's own, independent of verify/tc_formats).

Model (Khattak-Mikaitis arXiv:2512.07004 style, A100-like): operands RN to (1,8,7); products exact; the accumulator is
chained through the whole K loop in blocks of NFMA products: d = c + sum_{i in block} a_i b_i, where all NFMA+1 terms are
aligned to the largest exponent e_max (floor log2) and TRUNCATED (toward zero) to multiples of 2^(e_max-23-neab), summed
exactly, then normalised to binary32 with truncation (round toward zero, 24-bit significand).
"""
import numpy as np


def rn_1_8_7(x):
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    b = x32.view(np.uint32)
    r = ((b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)
    return np.where(np.isnan(x32), np.float32(np.nan), r)


def _expo(x):
    """floor(log2|x|) for x != 0, very negative for 0."""
    m, e = np.frexp(x)
    return np.where(x != 0, e - 1, -100000)


def _trunc_to(x, qexp):
    """truncate x toward zero to a multiple of 2^qexp (exact in binary64)."""
    return np.ldexp(np.trunc(np.ldexp(x, -qexp)), qexp)


def tc_block_fma(acc, P, neab=1):
    """acc: (...), P: (..., nb) exact products. Returns RZ-normalised binary32 value as float64."""
    terms = np.concatenate([acc[..., None], P], axis=-1)
    emax = _expo(terms).max(axis=-1)
    q = emax - 23 - neab
    s = _trunc_to(terms, q[..., None]).sum(axis=-1)       # exact (fits in < 30 bits of q)
    es = _expo(s)
    return np.where(s != 0, _trunc_to(s, es - 23), 0.0)


def tc_matmul(A, B, nfma=8, neab=1, round_ops=True, unique=True):
    """C = A @ B on the truncating engine. Returns float32. unique=True dedups identical rows/cols (exact shortcut)."""
    A = rn_1_8_7(A) if round_ops else np.asarray(A, np.float32)
    B = rn_1_8_7(B) if round_ops else np.asarray(B, np.float32)
    if unique:
        Au, ia = np.unique(A, axis=0, return_inverse=True)
        Bu, ib = np.unique(B.T, axis=0, return_inverse=True)
        if Au.shape[0] < A.shape[0] or Bu.shape[0] < B.shape[1]:
            return tc_matmul(Au, Bu.T, nfma, neab, False, False)[ia.ravel()][:, ib.ravel()]
    A = A.astype(np.float64)
    B = B.astype(np.float64)
    m, K = A.shape
    n = B.shape[1]
    acc = np.zeros((m, n))
    for k0 in range(0, K, nfma):
        P = A[:, k0:k0 + nfma, None] * B[None, k0:k0 + nfma, :]          # (m, nb, n) exact
        acc = tc_block_fma(acc, np.moveaxis(P, 1, -1), neab)
    return acc.astype(np.float32)


def tc_dot_prefix(a, b, nfma=8, neab=1):
    """Truncating chained dot product, returning the accumulator after every block (for tuning)."""
    a = rn_1_8_7(a).astype(np.float64)
    b = rn_1_8_7(b).astype(np.float64)
    acc, hist = np.zeros(()), []
    for k0 in range(0, a.size, nfma):
        acc = tc_block_fma(acc, a[k0:k0 + nfma] * b[k0:k0 + nfma], neab)
        hist.append(float(acc))
    return np.array(hist)


if __name__ == "__main__":
    # self-checks: exact sums stay exact; RZ never overshoots a nonnegative sum; error grows ~K for coherent terms
    rng = np.random.default_rng(0)
    A = rn_1_8_7(rng.integers(-8, 8, (5, 37)).astype(np.float32))
    B = rn_1_8_7(rng.integers(-8, 8, (37, 6)).astype(np.float32))
    assert np.array_equal(tc_matmul(A, B, unique=False), (A.astype(np.float64) @ B).astype(np.float32))
    for K in (128, 1024, 8192, 32768):
        g = rn_1_8_7(1 + rng.random(K).astype(np.float32))
        ex = float(np.sum(g.astype(np.float64) ** 2))
        tc = float(tc_matmul(g[None], g[:, None], unique=False)[0, 0])
        rn = float(np.matmul(g[None], g[:, None], dtype=np.float32)[0, 0])
        print(K, "trunc rel err %.3e (= %.0f * 2^-24)" % ((ex - tc) / ex, (ex - tc) / ex * 2 ** 24),
              " RN32 rel err %.1e" % ((ex - rn) / ex), " h_B5=%d" % (127 + -(-K // 128) - 1))
        assert tc <= ex


def tc_promoted_matmul(A, B, bk=128, nfma=8, neab=1, unique=True):
    """DeepGEMM-style promotion: each bk-long K-tile is chained from 0 on the truncating engine, then added into a
    binary32 master accumulator with ONE round-to-nearest add (CUDA-core FADD)."""
    A = rn_1_8_7(A); B = rn_1_8_7(B)
    if unique:
        Au, ia = np.unique(A, axis=0, return_inverse=True)
        Bu, ib = np.unique(B.T, axis=0, return_inverse=True)
        if Au.shape[0] < A.shape[0] or Bu.shape[0] < B.shape[1]:
            return tc_promoted_matmul(Au, Bu.T, bk, nfma, neab, False)[ia.ravel()][:, ib.ravel()]
    master = np.zeros((A.shape[0], B.shape[1]), np.float32)
    for k0 in range(0, A.shape[1], bk):
        T = tc_matmul(A[:, k0:k0 + bk], B[k0:k0 + bk], nfma, neab, round_ops=False, unique=False)
        master = (master + T).astype(np.float32)          # binary32 RN add
    return master
