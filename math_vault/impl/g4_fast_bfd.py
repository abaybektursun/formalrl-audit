"""G4 -- faster bit-exact IS-BFD state machine (phase-split stack machine), ctypes wrapper.

    records, nbins = records_from_histogram(hist, C)     # hist[v] = multiplicity of weight v, len <= C+1
    bins, nbins = bfd(w, C)                              # full REF-BFD assignment, w in {1..C}
    machine="auto" (default) | "g4" | "g8"               # both exact; auto = zero-regression guard g4::prefer_g4

records is an int64 array (T, 5) of (w, off, lo, hi, q) rows, identical to the record list of
verify/g2_bfd_ref.interval_sweep_records and to G8's machine (impl/g8/machine.hpp): sorted positions
off .. off+(hi-lo)*q-1 (order = weight desc, index asc) go to bin lo + (p-off)//q.  with_base=True appends
G8's sixth column base = C - residual of the bins before the visit.

The C++17 header impl/g4_fast_machine.hpp (+ impl/g4_fast_sort.hpp) is a drop-in for g8::Machine (same dw / dn /
begin / run_core / rec / run_rec / done interface; rec holds T = Machine::T valid records).  The library (built on
first use into impl/_build/, keyed by a hash of sources and flags) also links G8's machine (impl/g8/machine.hpp,
read-only): machine="g8" runs it, machine="auto" picks per histogram with g4::prefer_g4 (G8's default machine only
on dense histograms with 30-65% of the items above C/2, i.e. uniform-1..C-like; see benchmarks/g4_machine).
"""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import shutil
import subprocess
import threading

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRCS = ["g4_fast_capi.cpp", "g4_fast_machine.hpp", "g4_fast_sort.hpp", "g8/core.hpp", "g8/machine.hpp"]
_FLAGS = ["-O3", "-march=native", "-std=c++17", "-fopenmp", "-fno-fast-math", "-shared", "-fPIC", "-I" + _HERE]
_lib = None
MACHINES = {"auto": 0, "g4": 1, "g8": 2}
_lock = threading.Lock()
_tls = threading.local()


def _build():
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        raise RuntimeError("G4 needs a C++17 compiler (set CXX)")
    h = hashlib.sha1(" ".join(_FLAGS[:-1]).encode())
    for s in _SRCS:
        with open(os.path.join(_HERE, s), "rb") as f:
            h.update(s.encode() + f.read())
    bdir = os.path.join(_HERE, "_build")
    os.makedirs(bdir, exist_ok=True)
    so = os.path.join(bdir, f"libg4_fast_{h.hexdigest()[:12]}.so")
    with open(os.path.join(bdir, "g4.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(so):
            tmp = f"{so}.{os.getpid()}.tmp"
            r = subprocess.run([cxx, *_FLAGS, os.path.join(_HERE, _SRCS[0]), "-o", tmp], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("G4 build failed:\n" + r.stderr)
            os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    P, I64, I = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
    lib.g4_new.restype = P
    lib.g4_free.argtypes = [P]
    lib.g4_run_hist.restype = I64
    lib.g4_run_hist.argtypes = [P, P, I64, P, I]
    lib.g4_last_machine.restype = I
    lib.g4_last_machine.argtypes = [P]
    lib.g4_copy_records.argtypes = [P, P]
    lib.g4_bfd.restype = I64
    lib.g4_bfd.argtypes = [P, P, I64, I64, P, I]
    lib.g4_oracle_g8.restype = I64
    lib.g4_oracle_g8.argtypes = [P, I64, I, P, I64, P]
    return lib


def native(oracle: bool = False):
    """The loaded library (G4 + G8 machines; `oracle` kept for compatibility)."""
    global _lib
    with _lock:
        if _lib is None:
            _lib = _build()
        return _lib


class _M:                                          # one native machine per Python thread
    def __init__(self, lib):
        self.lib, self.p = lib, lib.g4_new()

    def __del__(self):
        self.lib.g4_free(self.p)


def _machine():
    m = getattr(_tls, "m", None)
    if m is None:
        m = _tls.m = _M(native())
    return m


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def _hist(hist, C):
    C = int(C)
    h = np.asarray(hist, dtype=np.int64).ravel()
    if C < 1 or C > (1 << 26) or h.size > C + 1:
        raise ValueError("need 1 <= C <= 2^26 and len(hist) <= C + 1")
    if h.size and (h[0] != 0 or (h < 0).any()):
        raise ValueError("hist[0] must be 0 and multiplicities non-negative")
    if int(h.sum()) > 0x7FFFFFFE:
        raise ValueError("total multiplicity must be < 2^31")
    out = np.zeros(C + 1, np.int64)
    out[:h.size] = h
    return out, C


def _mcode(machine):
    if machine not in MACHINES:
        raise ValueError("machine must be 'auto', 'g4' or 'g8'")
    return MACHINES[machine]


def records_from_histogram(hist, C, *, with_base=False, machine="auto"):
    """hist[v] = number of items of weight v -> (records int64 (T, 5 or 6), nbins).  Never touches items."""
    h, C = _hist(hist, C)
    m = _machine()
    nb = ctypes.c_int64(0)
    T = m.lib.g4_run_hist(m.p, _ptr(h), C, ctypes.byref(nb), _mcode(machine))
    if T < 0:
        raise ValueError("invalid histogram")
    out = np.empty((T, 6), np.int32)
    if T:
        m.lib.g4_copy_records(m.p, _ptr(out))
    return out[:, :6 if with_base else 5].astype(np.int64), int(nb.value)


def last_machine():
    """Machine used by this thread's last call: 'g4' or 'g8'."""
    return ("g4", "g8")[_machine().lib.g4_last_machine(_machine().p) - 1]


def bfd(weights, C, *, machine="auto"):
    """weights in {1..C} -> (bins int64 (N,), nbins), bit-identical to REF-BFD (THM-G2)."""
    w = np.ascontiguousarray(np.asarray(weights, dtype=np.int64).ravel())
    C = int(C)
    if w.size and (w.min() < 1 or w.max() > C):
        raise ValueError("weights must lie in {1..C}")
    w32 = w.astype(np.int32)
    bins = np.empty(w.size, np.int32)
    m = _machine()
    nb = m.lib.g4_bfd(m.p, _ptr(w32), w.size, C, _ptr(bins), _mcode(machine))
    if nb < 0:
        raise ValueError("invalid arguments")
    return bins.astype(np.int64), int(nb)


def g8_records(hist, C, mode=0):
    """Oracle: G8 machine records (mode 0 adaptive, 1 pairing heap, 3 segments only), int64 (T, 6), nbins."""
    h, C = _hist(hist, C)
    lib = native()
    D = int((h > 0).sum())
    Lg = int(C).bit_length()
    cap = min(int(h.sum()), D * (2 * Lg + 1)) + 4
    out = np.empty((cap, 6), np.int32)
    nb = ctypes.c_int64(0)
    T = lib.g4_oracle_g8(_ptr(h), C, int(mode), _ptr(out), cap, ctypes.byref(nb))
    return out[:T].astype(np.int64), int(nb.value)
