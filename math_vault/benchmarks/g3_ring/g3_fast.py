"""ctypes wrapper around g3_dp.cpp (exact DP kernel for G3, k in {2,3}).  The shared object is built on
first use into benchmarks/g3_ring/build/.  Bit-exact twin of verify/g3_ring_ref.solve_dp."""
from __future__ import annotations
import ctypes, os, subprocess, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "g3_dp.cpp")
_SO = os.path.join(_HERE, "build", "libg3dp.so")
_lib = None
sys.path.insert(0, os.path.join(_HERE, "..", "..", "verify"))
import g3_ring_ref as R  # noqa: E402

BIG_M = 1 << 60


def build(force=False):
    global _lib
    if _lib is not None and not force:
        return _lib
    os.makedirs(os.path.dirname(_SO), exist_ok=True)
    if force or not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(_SRC):
        subprocess.check_call(["g++", "-O2", "-std=c++17", "-ffp-contract=off", "-fPIC", "-shared",
                               "-o", _SO, _SRC])
    lib = ctypes.CDLL(_SO)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.g3_dp.restype = ctypes.c_int
    lib.g3_dp.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64)] + [ctypes.c_double] * 5 + \
        [ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, dp, dp,
         ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64)]
    _lib = lib
    return lib


STAT_NAMES = ["states_nonempty", "transitions", "dom_cmp", "max_front", "tuples", "workspace_bytes",
              "pruned", "states"]


def solve(sizes, params, k, M, variant="V", t_q=0.0, lex=False, C_prune=float("inf"), tol=0.0):
    """Exact optimum (primary objective; with lex=True also min barrier tail D among partitions with
    C_max <= C*(1+tol); tol <= 1e-6)."""
    lib = build()
    ag, bg, aw, bw, tau = R._P(params)
    T = len(sizes)
    S = np.zeros(T + 1, dtype=np.int64)
    S[1:] = np.cumsum(np.asarray(sizes, dtype=np.int64))
    Mi = BIG_M if M == float("inf") else int(M)
    C = ctypes.c_double()
    D = ctypes.c_double()
    cuts = np.zeros(max(T, 1), dtype=np.int32)
    nc = ctypes.c_int32()
    st = np.zeros(8, dtype=np.int64)
    rc = lib.g3_dp(T, S.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), ag, bg, aw, bw, t_q + tau,
                   int(k), Mi, 1 if variant == "F" else 0, 1 if lex else 0, float(C_prune), float(tol),
                   ctypes.byref(C), ctypes.byref(D), cuts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                   ctypes.byref(nc), st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
    if rc < 0:
        raise ValueError("g3_dp: unsupported k")
    out = {"feasible": rc == 0, "C_max": C.value, "stats": dict(zip(STAT_NAMES, (int(x) for x in st)))}
    if rc == 0:
        out["cuts"] = [int(x) for x in cuts[:nc.value]]
        if lex:
            out["D_min"] = D.value
            out["t_q_star"] = max(0.0, (C.value - (t_q + tau)) - D.value)
    else:
        out["cuts"] = None
    return out


def solve_lex(sizes, params, k, M, variant="V", prune=True, tol=0.0):
    """Two passes: primary (C*), then lexicographic with bound pruning at C*.  Returns the lex result with
    phi_star added and the primary stats under 'stats_primary'."""
    p = solve(sizes, params, k, M, variant)
    if not p["feasible"]:
        return p
    q = solve(sizes, params, k, M, variant, lex=True, C_prune=p["C_max"] if prune else float("inf"), tol=tol)
    assert q["C_max"] == p["C_max"], (q["C_max"], p["C_max"])
    q["stats_primary"] = p["stats"]
    q["cuts_primary"] = p["cuts"]
    q["phi_star"] = R.gathered_fraction(sizes, q["cuts"], params, k, M, variant, q["t_q_star"])[0]
    return q
