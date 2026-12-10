"""C5 drop-in: transposed fused block-E2M1 adjoint  Xbar = Zbar . What  (scale-before-round, THM-C5 / THM-C2 II.3a).

    codes, sc16, dp = pack(C, Sc)              # C: (M, d) E2M1 grid values, Sc: (M, ceil(d/16)) (1,8,7) scales
    Xbar = adjoint(Zbar, codes, sc16, d)       # (N, d) binary32, bit-identical to the fixed order below
    P, Xlr = lowrank(Zbar, A, B, alpha)        # P = Zbar B (N x s), Xlr = fl32(alpha * (P A))   (engine semantics)
    dispatch(n, d, mode, remat)                # calibrated "fused" | "materialise" guard (fitted constants below)

Fixed order (C++, numpy fallback and scalar reference agree bit for bit):
    Xbar[i,k] = fma(c[M-1,k], p[M-1], ... fma(c[1,k], p[1], fma(c[0,k], p[0], init)) ...),
    p[j] = rn187(fl32(Zbar[i,j] * Sc[j, k//16]))          (j ascending, every product c*p exact).
Build: g++ -O3 -march=native -fopenmp -std=c++17 into impl/_build/ on first use; if that fails, the numpy path runs.
"""
from __future__ import annotations

import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "c5_fused_e2m1_adjoint.cpp")
BUILD = os.path.join(HERE, "_build")
LIB = os.path.join(BUILD, "libc5.so")
CXX = ["g++", "-O3", "-march=native", "-fopenmp", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC"]
BLOCK_M, BLOCK_N, BLOCK_K, G = 64, 64, 256, 16       # samples, output features, reduction rows per tile; scale block
TILE_BYTES = BLOCK_K * BLOCK_N * 4 + BLOCK_K * (BLOCK_N // G) * 4 + BLOCK_K * BLOCK_N // 2 + BLOCK_K * BLOCK_M * 4 \
    + BLOCK_N * BLOCK_M * 4                         # = 159744 B = 156 KiB (asserted <= 192 KiB here and in C++)
SRAM_BUDGET = 192 * 1024
assert TILE_BYTES <= SRAM_BUDGET
LUT = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)

# ---- calibrated dispatch constants (benchmarks/c5_adjoint/results.json; Xeon 8488C, 2 threads, min of reps) ----------
# t_sigma(n) = M*d*(a_sigma + b_sigma*n) ns;  a in ns/weight (per call), b in ns/(weight*routed row).
CAL = {
    2880: {"fused_fwd": (0.059502, 0.0072237), "fused_adj": (0.13689, 0.0094346), "materialise": (0.10142, 0), "dense_fwd": (0.082355, 0.0064396), "dense_adj": (0.098541, 0.0095172)},
    4096: {"fused_fwd": (0.016812, 0.0070059), "fused_adj": (0.087985, 0.0095866), "materialise": (0.10195, 0), "dense_fwd": (0.048986, 0.0068924), "dense_adj": (0.28511, 0.0084463)},
}
CAL_REL_ERR = 0.3276          # max relative residual of the affine fits (the e of the regret theorem)

_lib = None
_lib_tried = False


def _load():
    """Compile once into impl/_build (atomic rename), load with ctypes; None if no compiler / no OpenMP."""
    global _lib, _lib_tried
    if _lib_tried:
        return _lib
    _lib_tried = True
    try:
        if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC):
            os.makedirs(BUILD, exist_ok=True)
            tmp = f"{LIB}.{os.getpid()}.tmp"
            subprocess.run(CXX + [SRC, "-o", tmp], check=True, capture_output=True, timeout=120)
            os.replace(tmp, LIB)
        lib = ctypes.CDLL(LIB)
    except (OSError, subprocess.SubprocessError):
        return None
    P, I = ctypes.c_void_p, ctypes.c_int
    for name, args in {"c5_fused_adjoint": [P, P, P, P, I, I, I, I], "c5_fused_adjoint_scalar": [P, P, P, P, I, I, I, I],
                       "c5_dense_adjoint": [P, P, P, I, I, I, I], "c5_materialise": [P, P, P, I, I],
                       "c5_thin": [P, I, P, P, I, I, I, I], "c5_block_sizes": [P]}.items():
        getattr(lib, name).argtypes, getattr(lib, name).restype = args, None
    lib.c5_tile_bytes.restype, lib.c5_simd_width.restype = ctypes.c_long, ctypes.c_int
    _lib = lib
    return lib


def _p(a):
    assert a.flags.c_contiguous, "kernel operands must be C-contiguous"   # strided views read wrong memory (kill C5-K1)
    return a.ctypes.data_as(ctypes.c_void_p)


def _w(a, dt, hi):
    """Weight words as C-contiguous `dt` (expert-bank views, Fortran order, wider ints); out-of-range values raise."""
    a = np.asarray(a)
    if a.dtype != dt:
        assert a.size == 0 or (a.min() >= 0 and a.max() <= hi), "weight words out of range for " + np.dtype(dt).name
    return np.ascontiguousarray(a, dtype=dt)


def rn187(x):
    """binary32 -> (1,8,7) round-to-nearest-even (bit trick; same as verify/float_formats.rn_1_8_7 on finite input)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)


def pack(C, Sc):
    """E2M1 values C (M, d), scales Sc (M, ceil(d/16)) in (1,8,7) -> (codes (M, dp/2) uint8, sc16 (M, dp/16), dp)."""
    C = np.asarray(C, dtype=np.float32)
    M, d = C.shape
    dp = -(-d // G) * G
    Cp = np.zeros((M, dp), np.float32)
    Cp[:, :d] = C
    mag = np.searchsorted(LUT[:8], np.abs(Cp))
    assert np.array_equal(LUT[:8][np.minimum(mag, 7)], np.abs(Cp)), "codes must lie on the E2M1 grid"
    code = (mag | (np.signbit(Cp) & (Cp != 0)) * 8).astype(np.uint8)
    codes = np.ascontiguousarray(code[:, 0::2] | (code[:, 1::2] << 4))
    S = np.ascontiguousarray(Sc, dtype=np.float32).reshape(M, dp // G)
    bits = S.view(np.uint32)
    assert not np.any(bits & 0xFFFF), "scales must be (1,8,7) numbers"
    return codes, np.ascontiguousarray(bits >> 16).astype(np.uint16), dp


def unpack(codes, sc16, dp):
    """-> (C (M, dp) float32 code values, Sc (M, dp/16) float32)."""
    nib = np.stack([codes & 15, codes >> 4], axis=-1).reshape(codes.shape[0], dp)
    return LUT[nib], (sc16.astype(np.uint32) << 16).view(np.float32)


def _to_t(Z, np_pad):
    Z = np.asarray(Z, dtype=np.float32)
    zt = np.zeros((Z.shape[1], np_pad), np.float32)
    zt[:, :Z.shape[0]] = Z.T
    return zt


def adjoint(Zbar, codes, sc16, d, Xinit=None, backend="auto"):
    """Xbar (N, d) = Zbar (N, M) . What with the fixed order; Xinit (N, d) accumulates.  backend: auto|simd|scalar|numpy."""
    Zbar = np.asarray(Zbar, dtype=np.float32)
    N, M = Zbar.shape
    codes, sc16 = _w(codes, np.uint8, 255), _w(sc16, np.uint16, 65535)
    dp = codes.shape[1] * 2
    assert codes.shape[0] == M and sc16.shape == (M, dp // 16), "codes (M, dp/2) / sc16 (M, dp/16) do not match Zbar"
    lib = _load() if backend != "numpy" else None
    if lib is None:
        assert backend in ("auto", "numpy"), "compiled kernel unavailable"
        return adjoint_np(Zbar, codes, sc16, d, Xinit)
    npad = max(G, -(-N // G) * G)
    zt = _to_t(Zbar, npad)
    xbt = _to_t(np.pad(np.asarray(Xinit, np.float32), ((0, 0), (0, dp - d))), npad) if Xinit is not None \
        else np.zeros((dp, npad), np.float32)
    fn = lib.c5_fused_adjoint_scalar if backend == "scalar" else lib.c5_fused_adjoint
    fn(_p(codes), _p(sc16), _p(zt), _p(xbt), M, dp, npad, int(Xinit is not None))
    return np.ascontiguousarray(xbt[:d, :N].T)


def adjoint_np(Zbar, codes, sc16, d, Xinit=None):
    """Pure-numpy fallback in the SAME fixed order (j ascending; float32 product exact, float32 add rounded)."""
    dp = codes.shape[1] * 2
    C, S = unpack(codes, sc16, dp)
    Z = np.asarray(Zbar, dtype=np.float32)
    acc = np.zeros((Z.shape[0], dp), np.float32)
    if Xinit is not None:
        acc[:, :d] = Xinit
    for j in range(C.shape[0]):
        p = rn187(Z[:, j:j + 1] * S[j][None, :])                 # (N, nb): fl32 product, one (1,8,7) rounding
        acc += np.repeat(p, G, axis=1) * C[j]                    # exact product, one binary32 rounding per add
    return acc[:, :d]


def adjoint_f64(Zbar, codes, sc16, d):
    """binary64 path of the same factorisation Xbar[:, blk b] = (Zbar * Sc[:, b]) C[:, blk b] (no operand rounding)."""
    dp = codes.shape[1] * 2
    C, S = unpack(codes, sc16, dp)
    Z = np.asarray(Zbar, dtype=np.float64)
    acc = np.zeros((Z.shape[0], dp))
    for j in range(C.shape[0]):
        acc += np.repeat(Z[:, j:j + 1] * S[j][None, :].astype(np.float64), G, axis=1) * C[j]
    return acc[:, :d]


def lowrank(Zbar, A, B, alpha, backend="auto"):
    """P = mm(Zbar, B), Xlr = fl32(alpha * mm(P, A)) with (1,8,7) operand casts, binary32 accumulation, fixed order."""
    Z, A, B = (np.asarray(t, dtype=np.float32) for t in (Zbar, A, B))
    N, (s, d) = Z.shape[0], A.shape
    lib = _load() if backend != "numpy" else None
    if lib is None:
        P = np.zeros((N, s), np.float32)
        for j in range(Z.shape[1]):
            P += rn187(Z[:, j:j + 1]) * rn187(B[j])[None, :]
        X = np.zeros((N, d), np.float32)
        for k in range(s):
            X += rn187(P[:, k:k + 1]) * rn187(A[k])[None, :]
        return P, np.float32(alpha) * X
    npad = max(G, -(-N // G) * G)
    zt, Bq, Aq = rn187(_to_t(Z, npad)), rn187(B), rn187(A)
    pt = np.zeros((s, npad), np.float32)
    lib.c5_thin(_p(Bq), s, _p(zt), _p(pt), Z.shape[1], s, npad, 0)
    pq, xt = rn187(pt), np.zeros((d, npad), np.float32)
    lib.c5_thin(_p(Aq), d, _p(pq), _p(xt), s, d, npad, 0)
    return np.ascontiguousarray(pt[:, :N].T), np.float32(alpha) * np.ascontiguousarray(xt[:, :N].T)


# ---- calibrated dispatch (THM-C5 Theorem 2) ----------------------------------------------------------------------------
def _cal(d):
    return CAL[min(CAL, key=lambda k: abs(k - d))]


def strategy_costs(n, d, M=None, mode="training", remat=1):
    """Fitted per-matrix time (ns) of a bucket of n routed rows: fused (F) and materialise + dense (Mt)."""
    c, Md = _cal(d), d * (M or d)
    t = {k: Md * (a + b * n) for k, (a, b) in c.items()}
    if mode == "inference":
        return {"fused": t["fused_fwd"], "materialise": t["materialise"] + t["dense_fwd"]}
    return {"fused": t["fused_fwd"] + t["fused_adj"],
            "materialise": remat * t["materialise"] + t["dense_fwd"] + t["dense_adj"]}


def dispatch(n, d, M=None, mode="training", remat=1, guard_e=0.0):
    """Per-bucket argmin of the fitted affine costs (ties -> fused, the 5-bit stream); empty bucket -> None.
    guard_e > 0: materialise only if fitted c_M < (1-e)/(1+e) fitted c_F  -> never slower than pure fused when every
    fitted coefficient is within relative error e (THM-C5 Theorem 2(c)); regret vs optimum <= regret_factor(e)**2."""
    if n <= 0:
        return None
    c = strategy_costs(n, d, M, mode, remat)
    return "materialise" if c["materialise"] < c["fused"] * (1 - guard_e) / (1 + guard_e) else "fused"


def threshold(d, mode="training", remat=1):
    """n* of Lemma III.1: materialise strictly cheaper iff n > n* (inf if the slopes never favour it)."""
    c0, c1 = strategy_costs(0, d, None, mode, remat), strategy_costs(1, d, None, mode, remat)
    da, db = c0["materialise"] - c0["fused"], (c1["materialise"] - c0["materialise"]) - (c1["fused"] - c0["fused"])
    return da / -db if db < 0 else float("inf")


def regret_factor(e):
    """Worst-case cost ratio chosen/optimal of the argmin rule when every fitted coefficient has relative error <= e."""
    return (1 + e) / (1 - e)
