"""G10 -- bit-exact CSR Best-Fit-Decreasing sequence packing with pipelined (run-granular) expansion.

    bins, nbins = pack(offsets, C)                              # offsets: int32/int64 CSR, w_i = off[i+1]-off[i]
    bins, inbin, nbins = pack(offsets, C, with_offsets=True)    # + token offset of each document in its row

Same contract and output as G8 (impl/g8_csr_is_bfd.py), bit for bit, for every thread count: documents in order
(length desc, index asc), each into the row of smallest remaining capacity >= length, ties to the lowest row,
else a new row.  Edge cases: length 0 -> row -1; length > C -> ValueError (oversize="error") or row -2
("mark"); decreasing offsets -> ValueError; N = 0 -> nbins 0.

Native C++17/OpenMP library (impl/g10_pipelined_bfd.hpp, which includes impl/g8/ and impl/g4_fast_machine.hpp
read-only), compiled on first use into impl/_build/ keyed by a hash of every source and the flags.  Without a
compiler it falls back to G8's wrapper (same results).

mode: "auto" (small path iff N <= C; else pipelined iff threads >= 8, D >= 12288, N <= 2^21), "small", "direct"
(G8-style index-order expansion after the machine), "pipelined".  machine: "auto" (g4::prefer_g4), "g4", "g8".
Deployment note (THM-G10 section 4): one thread per physical core (OMP_PLACES=cores OMP_PROC_BIND=spread) keeps
an SMT sibling off the sequential machine thread.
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
_SRC = os.path.join(_HERE, "g10_pipelined_bfd.hpp")
_DEPS = [_SRC, os.path.join(_HERE, "g4_fast_machine.hpp"), os.path.join(_HERE, "g4_fast_sort.hpp")]
_FLAGS = ["-O3", "-march=native", "-std=c++17", "-fopenmp", "-fno-fast-math", "-ffp-contract=off",
          "-shared", "-fPIC", "-w"]
_MODES = {"auto": 0, "small": 1, "direct": 2, "pipelined": 3}
_MACHINES = {"auto": 0, "g4": 1, "g8": 2}
_ERR = {-1: "offsets must be non-decreasing (int32 offsets wrap past 2^31-1: use int64)",
        -2: "a document is longer than the capacity C", -3: "invalid argument (need 1 <= C <= 2^26, N < 2^31)"}
_lib = None
_tls = threading.local()


def _build():
    """Compile once per source hash into impl/_build/ under a file lock; return the CDLL or None."""
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None or not all(os.path.exists(p) for p in _DEPS):
        return None
    h = hashlib.sha1(" ".join(_FLAGS).encode())
    for path in _DEPS + sorted(glob.glob(os.path.join(_HERE, "g8", "*"))):
        with open(path, "rb") as f:
            h.update(os.path.basename(path).encode() + f.read())
    bdir = os.path.join(_HERE, "_build")
    os.makedirs(bdir, exist_ok=True)
    so = os.path.join(bdir, f"libg10_pipelined_bfd_{h.hexdigest()[:12]}.so")
    with open(os.path.join(bdir, "g10.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(so):
            tmp = f"{so}.{os.getpid()}.tmp"
            r = subprocess.run([cxx, *_FLAGS, "-I", _HERE, "-x", "c++", _SRC, "-o", tmp],
                               capture_output=True, text=True)
            if r.returncode != 0:
                return None
            os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    P, I64, I32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
    lib.g10_ws_new.restype = P
    lib.g10_ws_free.argtypes = [P]
    lib.g10_set_guard.argtypes = [I64, I32, I32]
    lib.g10_bfd_csr.restype = I64
    lib.g10_bfd_csr.argtypes = [P, P, I32, I64, I64, P, P, I32, I32, I32, I32, P]
    return lib


def native():
    """The loaded native library, or None (fallback to G8's wrapper)."""
    global _lib
    if _lib is None:
        _lib = _build() or False
    return _lib or None


def set_guard(pipe_min_d=12288, spin_rounds=8, chunk0_div=4):
    """Tuning knobs (tests only; the output never depends on them)."""
    lib = native()
    if lib is not None:
        lib.g10_set_guard(int(pipe_min_d), int(spin_rounds), int(chunk0_div))


class _WS:                                            # one native workspace per Python thread
    def __init__(self, lib):
        self.lib, self.p = lib, lib.g10_ws_new()

    def __del__(self):
        self.lib.g10_ws_free(self.p)


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def pack(offsets, C, *, with_offsets=False, oversize="error", threads=None, mode="auto", machine="auto",
         out=None, out_inbin=None, stats=None):
    """CSR offsets (N+1,) -> (bins int32 (N,), [inbin int32 (N,)], nbins).  See the module docstring."""
    off = np.asarray(offsets)
    if off.dtype not in (np.int32, np.int64):
        off = off.astype(np.int64)
    off = np.ascontiguousarray(off.ravel())
    N = max(off.size - 1, 0)
    if oversize not in ("error", "mark") or mode not in _MODES or machine not in _MACHINES:
        raise ValueError("bad oversize / mode / machine")
    lib = native()
    if lib is None:                                   # pragma: no cover - no compiler
        import importlib.util
        spec = importlib.util.spec_from_file_location("g8_csr_is_bfd", os.path.join(_HERE, "g8_csr_is_bfd.py"))
        g8 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(g8)
        return g8.pack(off, C, with_offsets=with_offsets, oversize=oversize, threads=threads, out=out,
                       out_inbin=out_inbin)
    bins = np.empty(N, np.int32) if out is None else out
    inb = (np.empty(N, np.int32) if out_inbin is None else out_inbin) if with_offsets else None
    for a in (bins, inb):
        if a is not None and (a.dtype != np.int32 or a.shape != (N,) or not a.flags.c_contiguous):
            raise ValueError("outputs must be C-contiguous int32 arrays of length N")
    ws = getattr(_tls, "ws", None)
    if ws is None:
        ws = _tls.ws = _WS(lib)
    st = np.zeros(10, np.int64)
    nb = lib.g10_bfd_csr(ws.p, _ptr(off), int(off.dtype == np.int64), N, int(C), _ptr(bins),
                         None if inb is None else _ptr(inb), int(oversize == "mark"), int(threads or 0),
                         _MODES[mode], _MACHINES[machine], _ptr(st))
    if stats is not None:
        stats.update(T=int(st[0]), D=int(st[1]), nbins=int(st[2]),
                     path={0: "none", 1: "small", 2: "direct", 3: "pipelined"}[int(st[3])], threads=int(st[4]),
                     t_hist_ns=int(st[5]), t_machine_ns=int(st[6]), t_after_ns=int(st[7]),
                     machine={0: "none", 1: "g4", 2: "g8"}[int(st[8])])
    if nb < 0:
        raise ValueError(_ERR[int(nb)])
    return (bins, inb, int(nb)) if with_offsets else (bins, int(nb))
