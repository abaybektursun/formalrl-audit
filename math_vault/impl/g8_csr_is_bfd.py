"""G8 -- zero-copy CSR sequence packing by bit-exact Best-Fit-Decreasing + coalesced bf16 arena staging.

    bins, nbins = pack(offsets, C)                       # offsets: int32/int64 CSR, w_i = offsets[i+1]-offsets[i]
    bins, inbin, nbins = pack(offsets, C, with_offsets=True)   # + token offset of each document in its row
    arena, arena_off = stage_arena([B0, B1, ...], [a0, a1, ...])  # rn_1_8_7(a_k * B_k) as uint16 bf16 bits

pack: bins[i] is bit-identical to REF-BFD (THM-G2): documents in order (length desc, index asc), each into the
row of smallest remaining capacity >= length (ties -> lowest row index), else a new row.  inbin[i] = C - residual
of its row just before placement (rows are laid out in placement order, no gaps).  Edge cases:
    length 0          -> bins = -1, inbin = -1, ignored by the packing
    length > C        -> oversize="error": ValueError;  oversize="mark": bins = -2, inbin = -1
    offsets decrease  -> ValueError;  N = 0 -> empty output, nbins = 0;  int64 offsets beyond 2^31 are fine.
    int32 offsets are valid only while the token total is <= 2^31-1 (65,535 rows of 32768); a wrapped int32 cumsum
    always contains a decrease and is rejected (KILL-G8-4): build offsets in int64.
The offsets buffer is read in place (no copy) when it is a C-contiguous int32/int64 array; `out=`/`out_inbin=`
(int32, length N) avoid allocating outputs.  Results do not depend on `threads`.

stage_arena: arena[arena_off[k] + j] = bits of float_formats.rn_1_8_7(D(alpha_k) * np.asarray(B_k).ravel() in D),
D = B_k.dtype (promote="input", the G8 spec, = verify/g8_arena_ref.arena_ref) or D = dtype of the literal numpy
product B_k * alpha_k (promote="numpy": a np.float64 alpha on float32 B gives a float64 product).  A float64
product is rounded to float32 and then to bf16 (double rounding, exactly as rn_1_8_7 does).  arena_off[k] is a multiple
of 32 elements (64 bytes), the arena base is 64-byte aligned, padding is 0.

Native C++17/OpenMP library (unity file impl/g8_csr_is_bfd.cpp + modules impl/g8/) built on first use into impl/_build/; without a compiler
the module falls back to numpy + impl/g2_interval_sweep_bfd.py (same results, slower).
"""
from __future__ import annotations

import ctypes
import fcntl
import glob
import hashlib
import os
import shutil
import subprocess
import threading

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "g8_csr_is_bfd.cpp")
_FLAGS = ["-O3", "-march=native", "-std=c++17", "-fopenmp", "-fno-fast-math", "-ffp-contract=off",
          "-shared", "-fPIC"]
_ERR = {-1: "offsets must be non-decreasing (int32 offsets wrap once the token total exceeds 2^31-1: use int64)", -2: "a document is longer than the capacity C",
        -3: "invalid argument (need 1 <= C <= 2^26, N < 2^31)"}
_lib = None
_tls = threading.local()
ALIGN = 32                                            # arena alignment in uint16 elements (= 64 bytes)


def _build():
    """Compile (once per source hash) into impl/_build/ under a file lock; return the CDLL or None."""
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None or not os.path.exists(_SRC):
        return None
    h = hashlib.sha1(" ".join(_FLAGS).encode())
    for path in [_SRC] + sorted(glob.glob(os.path.join(_HERE, "g8", "*"))):   # unity file + all modules
        with open(path, "rb") as f:
            h.update(path.encode() + f.read())
    tag = h.hexdigest()[:12]
    bdir = os.path.join(_HERE, "_build")
    os.makedirs(bdir, exist_ok=True)
    so = os.path.join(bdir, f"libg8_csr_is_bfd_{tag}.so")
    with open(os.path.join(bdir, "g8.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(so):
            tmp = f"{so}.{os.getpid()}.tmp"
            r = subprocess.run([cxx, *_FLAGS, _SRC, "-o", tmp], capture_output=True, text=True)
            if r.returncode != 0:
                return None
            os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    P, I64, I32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
    lib.g8_ws_new.restype = P
    lib.g8_ws_free.argtypes = [P]
    lib.g8_bfd_csr.restype = I64
    lib.g8_bfd_csr.argtypes = [P, P, I32, I64, I64, P, P, I32, I32, I32, P]
    lib.g8_arena_stage.restype = I32
    lib.g8_arena_stage.argtypes = [I64, P, P, P, P, P, P, I32]
    return lib


def native():
    """The loaded native library, or None (pure-numpy fallback)."""
    global _lib
    if _lib is None:
        _lib = _build() or False
    return _lib or None


class _WS:                                            # one native workspace per Python thread (ctypes drops the GIL)
    def __init__(self, lib):
        self.lib, self.p = lib, lib.g8_ws_new()

    def __del__(self):
        self.lib.g8_ws_free(self.p)


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def pack(offsets, C, *, with_offsets=False, oversize="error", threads=None, out=None, out_inbin=None,
         path=0, stats=None):
    """CSR offsets (N+1,) -> (bins int32 (N,), [inbin int32 (N,)], nbins).  See module docstring."""
    off = np.asarray(offsets)
    if off.dtype not in (np.int32, np.int64):
        off = off.astype(np.int64)
    off = np.ascontiguousarray(off.ravel())
    N = max(off.size - 1, 0)
    if oversize not in ("error", "mark"):
        raise ValueError("oversize must be 'error' or 'mark'")
    bins = np.empty(N, np.int32) if out is None else out
    inb = (np.empty(N, np.int32) if out_inbin is None else out_inbin) if with_offsets else None
    for a in (bins, inb):
        if a is not None and (a.dtype != np.int32 or a.shape != (N,) or not a.flags.c_contiguous):
            raise ValueError("outputs must be C-contiguous int32 arrays of length N")
    lib = native()
    if lib is None:
        nb = _pack_numpy(off, int(C), oversize == "mark", bins, inb)
    else:
        ws = getattr(_tls, "ws", None)
        if ws is None:
            ws = _tls.ws = _WS(lib)
        st = np.zeros(12, np.int64)
        nb = lib.g8_bfd_csr(ws.p, _ptr(off), int(off.dtype == np.int64), N, int(C), _ptr(bins),
                            None if inb is None else _ptr(inb), int(oversize == "mark"), int(threads or 0),
                            int(path), _ptr(st))
        if stats is not None:
            stats.update(T=int(st[0]), D=int(st[1]), nbins=int(st[2]), path=("small", "dense")[int(st[3]) - 1]
                         if st[3] else "none", threads=int(st[4]), t_sort_ns=int(st[5]), t_machine_ns=int(st[6]),
                         t_expand_ns=int(st[7]))
        if nb < 0:
            raise ValueError(_ERR[int(nb)])
    return (bins, inb, int(nb)) if with_offsets else (bins, int(nb))


def _pack_numpy(off, C, mark, bins, inb):
    """Fallback: same contract via impl/g2_interval_sweep_bfd.py (REF-BFD on the valid documents)."""
    if not 1 <= C <= (1 << 26):
        raise ValueError(_ERR[-3])
    w = np.diff(off.astype(np.int64))
    if np.any(w < 0):
        raise ValueError(_ERR[-1])
    if np.any(w > C) and not mark:
        raise ValueError(_ERR[-2])
    valid = (w >= 1) & (w <= C)
    bins[:] = np.where(w == 0, -1, -2)
    if inb is not None:
        inb[:] = -1
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return 0
    import importlib.util
    spec = importlib.util.spec_from_file_location("g2_isbfd", os.path.join(_HERE, "g2_interval_sweep_bfd.py"))
    g2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g2)
    b, nb = g2.bfd(w[idx], C)
    bins[idx] = b
    if inb is not None:                               # prefix sums of weights per bin in placement order
        wv = w[idx]
        order = np.lexsort((np.arange(idx.size), -wv, b))     # by bin, then (w desc, index asc)
        ws = wv[order]
        cs = np.cumsum(ws) - ws
        first = np.r_[0, np.flatnonzero(np.diff(b[order])) + 1]
        start = np.repeat(cs[first], np.diff(np.r_[first, order.size]))
        tmp = np.empty(idx.size, np.int64)
        tmp[order] = cs - start
        inb[idx] = tmp
    return int(nb)


def arena_layout(sizes):
    """Element offsets (K+1,) int64: arena_off[k+1] = arena_off[k] + ceil(n_k / 32) * 32."""
    n = np.asarray(list(sizes), np.int64).reshape(-1)
    return np.concatenate([[0], np.cumsum((n + ALIGN - 1) // ALIGN * ALIGN)]).astype(np.int64)


def _aligned_u16(n):
    raw = np.empty(n + ALIGN, np.uint16)
    s = (-raw.ctypes.data % 64) // 2
    return raw[s:s + n]


def stage_arena(Bs, alphas, *, threads=None, out=None, promote="input"):
    """[B_k], [alpha_k] -> (arena uint16, arena_off int64 (K+1,)).  Bit-exact rn_1_8_7(alpha_k * B_k)."""
    srcs, modes, avals = [], [], []
    for B, a in zip(Bs, alphas, strict=True):
        B = np.asarray(B)
        if B.dtype not in (np.float32, np.float64):
            raise TypeError("arena sources must be float32 or float64")
        with np.errstate(all="ignore"):
            dt = B.dtype if promote == "input" else (np.zeros(1, B.dtype) * a).dtype
        if dt not in (np.float32, np.float64):
            raise TypeError(f"unsupported product dtype {dt}")
        srcs.append(np.ascontiguousarray(B).reshape(-1))
        modes.append(0 if dt == np.float32 else (1 if B.dtype == np.float32 else 2))
        with np.errstate(all="ignore"):
            avals.append(float(dt.type(a)))
    aoff = arena_layout(s.size for s in srcs)
    arena = _aligned_u16(int(aoff[-1])) if out is None else out
    if arena.dtype != np.uint16 or arena.size < aoff[-1] or not arena.flags.c_contiguous:
        raise ValueError("out must be a C-contiguous uint16 array of length >= arena_off[-1]")
    lib = native()
    K = len(srcs)
    if lib is None or K == 0:
        for k, (s, m, a) in enumerate(zip(srcs, modes, avals)):
            with np.errstate(all="ignore"):
                prod = s * np.float32(a) if m == 0 else s.astype(np.float64) * a
            x = np.asarray(prod, np.float32).view(np.uint32)
            r = ((x + np.uint32(0x7FFF) + ((x >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
            arena[aoff[k]:aoff[k + 1]] = 0
            arena[aoff[k]:aoff[k] + s.size] = np.where(np.isnan(prod), np.uint16(0x7FC0), r)
        return arena, aoff
    ptrs = (ctypes.c_void_p * K)(*[s.ctypes.data for s in srcs])
    md = np.asarray(modes, np.int32)
    n = np.asarray([s.size for s in srcs], np.int64)
    al = np.asarray(avals, np.float64)
    rc = lib.g8_arena_stage(K, ptrs, _ptr(md), _ptr(n), _ptr(al), _ptr(aoff), _ptr(arena), int(threads or 0))
    if rc != 0:
        raise ValueError("arena staging failed")
    return arena, aoff
