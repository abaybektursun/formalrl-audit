"""C7 drop-in: small-bucket register paths + single-read fused recompute/X_bar stream for frozen block-E2M1 weights.

    Xbar = small_adjoint(Zbar, codes, sc16, d)          # == c5.adjoint bit for bit, cost ~ N_r (not 16 ceil(N_r/16))
    Z    = small_forward(X, codes, sc16, M)              # == C2 c2_fused_forward bit for bit (no bias), N_r rows
    Xbar, Zbar, H = fused_backward(X, codes, sc16, bias, hb)   # C1 gate|up bucket backward with recompute, W read once
    adjoint(Zbar, codes, sc16, d)                        # calibrated guarded dispatch C7 | C5 (THM-C5 Theorem 2(c))
    dispatch(n, d, op)                                   # op in {"adjoint", "forward", "backward"} -> "c7" | "c5"

Storage = C5/C2 (nibble codes + top 16 bits of (1,8,7) scales, 5 bits/weight).  fused_backward expects the packed
gate|up rows in the C1 panel order (panel_perm); hb = w (.) (Ybar D) per bucket row (the K3 product, computed before).
Every path performs exactly the C5 / C2 fixed-order IEEE operations per output (THM-C7 Theorem 1).
Build: g++ -O3 -march=native -fopenmp -std=c++17 into impl/_build/libc7.so on first use (needs AVX-512F/BW/VL);
without it every call falls back to C5 (adjoint) / raises (forward, fused) -- the dispatch then reports "c5".
"""
from __future__ import annotations

import ctypes
import os
import subprocess

import numpy as np

import c5_fused_e2m1_adjoint as c5

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, DEP = os.path.join(HERE, "c7_small_bucket_e2m1_adjoint.cpp"), os.path.join(HERE, "c5_fused_e2m1_adjoint.cpp")
LIB = os.path.join(c5.BUILD, "libc7.so")
CXX = c5.CXX
BLOCK_M, BLOCK_N, BLOCK_K, G, PANEL_H = 16, 256, 128, 16, 64   # rows, features, reduction rows per tile; panel = 64+64
NBT = BLOCK_N // G
TILE_ADJ = BLOCK_K * (NBT * 8 + NBT * 2 + 64 + 64) + BLOCK_M * BLOCK_N * 4   # 53248 B: codes, scales, Zbar, P, Xbar
TILE_FWD = 16 * 64 + 2 * 8 * 64 + BLOCK_M * 128 * 4 + BLOCK_M * BLOCK_K * 4   # 18432 B: code lines, scales, X, Z
SRAM_BUDGET = 192 * 1024
assert max(TILE_ADJ, TILE_FWD) <= SRAM_BUDGET


def panel_l2_bytes(d, n=BLOCK_M):
    """L2 residency of the fused stream: one 128-row code+scale panel, the X chunk and the Xbar chunk (all <= 2 MiB)."""
    dp = -(-d // G) * G
    return BLOCK_K * dp * 5 // 8 + 2 * min(n, BLOCK_M) * dp * 4


# ---- calibrated dispatch constants (benchmarks/c7_adjoint/results.json; Xeon 8488C, 1 thread, medians, cold W) --------
# ns per weight (Md = M d): C5 adjoint a + b np; C2 forward / C5 backward (C2 recompute + epilogue + C5) a + b np +
# c (passes - 1) (+ epilogue ns per element x n Mf); C7 one 16-row chunk a + b n + c / BB(n), later chunks x omega.
CAL = {
    2880: {"c5_adj": (0.352645, 0.025271), "c2_fwd": (0.153705, 0.0172785, 0.178456), "c5_bwd": (0.576905, 0.0365653, 0.161104),
           "c7_adj": (0.120015, 0.0142809, 0.142645, 0.887704),
           "c7_fwd": (0.105267, 0.0165057, 0.00181359, 0.993237),
           "c7_fused": (0.147188, 0.0416461, 0.0250131, 0.879066),
           "epilogue_ns_per_elem": 11.9885},
    4096: {"c5_adj": (0.422001, 0.0233808), "c2_fwd": (0.213374, 0.0167935, 0.23807), "c5_bwd": (0.694578, 0.0356545, 0.186352),
           "c7_adj": (0.190356, 0.0210843, 0, 0.936295),
           "c7_fwd": (0.102556, 0.0179302, 0, 1.14296),
           "c7_fused": (0.138893, 0.0461757, 0, 0.981525),
           "epilogue_ns_per_elem": 14.6188},
}
C7_MAX_ROWS = 64              # calibrated range: larger buckets always take C5 / C2 (no extrapolated dispatch)
CAL_REL_ERR = 0.1067            # max relative residual of the fits over every recorded cell (the e of THM-C5 Thm 2)

_lib, _tried = None, False


def _load():
    global _lib, _tried
    if _tried:
        return _lib
    _tried = True
    try:
        if not os.path.exists(LIB) or os.path.getmtime(LIB) < max(os.path.getmtime(SRC), os.path.getmtime(DEP)):
            os.makedirs(c5.BUILD, exist_ok=True)
            tmp = f"{LIB}.{os.getpid()}.tmp"
            subprocess.run(CXX + ["-I", HERE, SRC, "-o", tmp], check=True, capture_output=True, timeout=180)
            os.replace(tmp, LIB)
        lib = ctypes.CDLL(LIB)
    except (OSError, subprocess.SubprocessError):
        return None
    lib.c7_simd_width.restype = ctypes.c_int
    if lib.c7_simd_width() != 16:
        return None
    P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    for name, args in {"c7_small_adjoint": [P, P, P, P, I, I, I, I], "c7_small_forward": [P, P, P, P, I, I, I],
                       "c7_silu_epilogue": [P, P, P, F, P, P, P, ctypes.c_long], "c7_block_sizes": [P],
                       "c7_fused_backward": [P, P, P, P, P, I, I, I, F, P, P, P, P, I]}.items():
        getattr(lib, name).argtypes, getattr(lib, name).restype = args, None
    _lib = lib
    return lib


_p = c5._p


def available():
    return _load() is not None


def _f32(a, cols=None, copy=False):
    """float32, C-contiguous, zero-padded to `cols` columns; copy=True never aliases the caller's array."""
    a = np.array(a, dtype=np.float32, order="C", copy=True) if copy else np.ascontiguousarray(a, dtype=np.float32)
    if cols is not None and a.shape[1] != cols:
        a = np.ascontiguousarray(np.pad(a, ((0, 0), (0, cols - a.shape[1]))))
    return a


def _wts(codes, sc16, M=None):
    """C-contiguous uint8 / uint16 weight words (C5 _w: expert-bank views, Fortran order, wider ints) + shape check."""
    codes, sc16 = c5._w(codes, np.uint8, 255), c5._w(sc16, np.uint16, 65535)
    assert sc16.shape == (codes.shape[0], codes.shape[1] // 8) and (M is None or codes.shape[0] == M), "weight shapes"
    return codes, sc16


def small_adjoint(Zbar, codes, sc16, d, Xinit=None):
    """Xbar (N, d) = Zbar (N, M) What (+ Xinit), C5 fixed order; rows in chunks of 16 (rows are independent)."""
    codes, sc16 = _wts(codes, sc16, np.shape(Zbar)[1])
    lib = _load()
    if lib is None:
        return c5.adjoint(Zbar, codes, sc16, d, Xinit)
    Z = _f32(Zbar)
    (N, M), dp = Z.shape, codes.shape[1] * 2
    xs = _f32(Xinit, dp, copy=True) if Xinit is not None else np.zeros((N, dp), np.float32)
    for r0 in range(0, N, BLOCK_M):
        n = min(BLOCK_M, N - r0)
        zt = np.zeros((M, BLOCK_M), np.float32)
        zt[:, :n] = Z[r0:r0 + n].T
        lib.c7_small_adjoint(_p(codes), _p(sc16), _p(zt), _p(xs[r0:]), M, dp, n, int(Xinit is not None))
    return np.ascontiguousarray(xs[:, :d])


def small_forward(X, codes, sc16, M=None):
    """Z (N, M) = X What^T in the C2 fixed order (block partial sums scaled in the accumulator), rows in chunks of 16."""
    lib = _load()
    assert lib is not None, "C7 kernel unavailable (needs AVX-512)"
    codes, sc16 = _wts(codes, sc16)
    dp = codes.shape[1] * 2
    X = _f32(X, dp)
    M = codes.shape[0] if M is None else M
    Z = np.zeros((X.shape[0], M), np.float32)
    for r0 in range(0, X.shape[0], BLOCK_M):
        n = min(BLOCK_M, X.shape[0] - r0)
        lib.c7_small_forward(_p(codes), _p(sc16), _p(X[r0:]), _p(Z[r0:]), M, dp, n)
    return Z


def panel_perm(Mf, h=PANEL_H):
    """Row order of the packed gate|up operand (= THM-C1 _pack_perm): panel p = [G rows ph:ph+h ; U rows ph:ph+h]."""
    return np.concatenate([np.r_[j:min(j + h, Mf), Mf + j:Mf + min(j + h, Mf)] for j in range(0, Mf, h)])


def fused_backward(X, codes, sc16, bias, hb, beta=1.0, Xinit=None, want_z=False):
    """C1 bucket backward with recompute (SiLU gate), packed rows in panel order (2 Mf rows):
    Z = X W^T + bias;  Zbar = SiLU-gated cotangent with hb;  Xbar (+)= Zbar W.   Each 5-bit weight read from DRAM once.
    Returns (Xbar (N, d), Zbar (N, 2Mf) panel order, H (N, Mf) feature order[, Z (N, 2Mf)])."""
    lib = _load()
    assert lib is not None, "C7 kernel unavailable (needs AVX-512)"
    codes, sc16 = _wts(codes, sc16)
    dp, M2 = codes.shape[1] * 2, codes.shape[0]
    Xs, hb = _f32(X, dp), _f32(hb)
    N, d, Mf = Xs.shape[0], np.shape(X)[1], M2 // 2
    assert hb.shape == (N, Mf) and np.shape(bias) == (M2,)
    xbar = _f32(Xinit, dp, copy=True) if Xinit is not None else np.zeros((N, dp), np.float32)
    zbar, h = np.zeros((N, M2), np.float32), np.zeros((N, Mf), np.float32)
    z = np.zeros((N, M2), np.float32) if want_z else None
    lib.c7_fused_backward(_p(codes), _p(sc16), _p(_f32(bias)), _p(Xs), _p(hb), N, Mf, dp, float(beta), _p(zbar), _p(h),
                          _p(z) if want_z else None, _p(xbar), int(Xinit is not None))
    out = (np.ascontiguousarray(xbar[:, :d]), zbar, h)
    return out + (z,) if want_z else out


def silu_epilogue(zg, zu, hb, beta=1.0):
    """The fused kernel's binary32 epilogue alone: (dZG, dZU, H) -- C1 engine formulas, same operation order."""
    lib = _load()
    zg, zu, hb = (_f32(np.atleast_2d(t)) for t in (zg, zu, hb))
    out = [np.zeros_like(zg) for _ in range(3)]
    lib.c7_silu_epilogue(_p(zg), _p(zu), _p(hb), float(beta), *(_p(o) for o in out), zg.size)
    return tuple(out)


# ---- calibrated guarded dispatch (THM-C5 Theorem 2 re-fitted, THM-C7 section 4) ---------------------------------------
def _cal(d):
    return CAL[min(CAL, key=lambda k: abs(k - d))]


def bb_of(n):
    """Adjoint blocks per pass for n rows (= C++ bb_of): largest power of two with n * BB <= 16."""
    b = 1
    while b * 2 * n <= 16:
        b *= 2
    return b


def passes(npad):
    """C2 sample-tile passes (greedy V in {4, 2, 1} vectors of 16)."""
    nv = npad // G
    return nv // 4 + (nv % 4) // 2 + nv % 2


def _c7(c, Md, n):
    one = lambda m: Md * (c[0] + c[1] * m + c[2] / bb_of(m)) if m > 0 else 0.0
    q, r = divmod(n, BLOCK_M)
    return one(n) if n <= BLOCK_M else one(BLOCK_M) + c[3] * ((q - 1) * one(BLOCK_M) + one(r))


def costs(n, d, M=None):
    """Fitted per-bucket time (ns) of every strategy for one frozen matrix (M x d; M defaults to the GU height 2d)."""
    c, M = _cal(d), M or 2 * d
    Md, npad = M * d, BLOCK_M * -(-n // BLOCK_M)
    lin = lambda k: Md * (c[k][0] + c[k][1] * npad + (c[k][2] * (passes(npad) - 1) if len(c[k]) > 2 else 0.0))
    return {"c5_adj": lin("c5_adj"), "c2_fwd": lin("c2_fwd"),
            "c5_bwd": lin("c5_bwd") + c["epilogue_ns_per_elem"] * n * M / 2,
            **{k: _c7(c[k], Md, n) for k in ("c7_adj",
           "c7_fwd",
           "c7_fused")}}


PAIRS = {"adjoint": ("c7_adj", "c5_adj"), "forward": ("c7_fwd", "c2_fwd"), "backward": ("c7_fused", "c5_bwd")}


def dispatch(n, d, op="adjoint", M=None, guard_e=None):
    """'c7' iff fitted c7 < (1-e)/(1+e) * fitted C5-baseline (guarded rule: never slower than C5 when every fitted cost is
    within relative error e); empty bucket -> None.  op 'backward' = recompute + Xbar (fused stream vs C2 + C5)."""
    if n <= 0:
        return None
    if _load() is None or n > C7_MAX_ROWS:
        return "c5"
    e = CAL_REL_ERR if guard_e is None else guard_e
    a, b = PAIRS[op]
    c = costs(n, d, M)
    return "c7" if c[a] < c[b] * (1 - e) / (1 + e) else "c5"


def c7_ranges(d, op="adjoint", M=None, guard_e=None):
    """Maximal runs [(lo, hi), ...] of n in 1..C7_MAX_ROWS where dispatch picks C7.  dispatch is the per-n inequality
    above, NOT a threshold: C5 / C2 pay for 16 ceil(n/16) rows (sawtooth), so the C7 set has gaps just below 32, 48, 64."""
    runs = []
    for n in range(1, C7_MAX_ROWS + 1):
        if dispatch(n, d, op, M, guard_e) == "c7":
            runs[-1:] = [(runs[-1][0], n)] if runs and runs[-1][1] == n - 1 else runs[-1:] + [(n, n)]
    return runs


def adjoint(Zbar, codes, sc16, d, Xinit=None):
    """Dispatching drop-in for c5.adjoint (identical bits on both branches)."""
    n = np.shape(Zbar)[0]
    if dispatch(n, d, "adjoint", codes.shape[0]) == "c7":
        return small_adjoint(Zbar, codes, sc16, d, Xinit)
    return c5.adjoint(Zbar, codes, sc16, d, Xinit)


regret_factor = c5.regret_factor
