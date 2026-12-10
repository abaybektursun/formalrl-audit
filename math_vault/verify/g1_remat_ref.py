"""G1 -- prefix-constrained multiple-choice knapsack (PC-MCK) for chain / periodic
rematerialization.  Reference solvers, simulator and instance generators.

Model (notes/coord-4/SPEC.md, section G1).  Stages 0..N-1 (SPEC: 1..N), executed forward
0,1,..,N-1 and then backward N-1,..,0.  Stage i picks y_i in {0..C-1} (default C = 3,
names "RQX" = recompute / 8-bit quantised store / exact 16-bit store).

    m[i, y]  persistent bytes held from the end of forward(i) to the end of backward(i)
    a[i, y]  peak bytes attributable to stage i while forward(i) or backward(i) executes
             (= max(fwd[i, y], bwd[i, y]) when the two are supplied separately)
    t[i, y]  time penalty,   e[i, y]  squared-error contribution
    U[i]     decision-independent bytes alive while stage i executes;  M[i] = M_max - U[i]

    minimise sum_i t[i, y_i]
    s.t.     P_{i-1}(y) + a[i, y_i] <= M[i]   for every i,   P_{i-1} = sum_{j<i} m[j, y_j]
             sum_i e[i, y_i] <= E_max

Everything here is exact.  All solvers accumulate P, E and cost LEFT TO RIGHT in binary64, and
the dominance / min operations are monotone, so brute force, the Pareto DP and the table DP
return BIT-IDENTICAL optimal values even for non-integer data.  The threshold enumeration
minimises over a sub-family of assignments, so on non-integer data its value can differ from the
others in the last ulp (a permutation of the same multiset of t's sums to a neighbouring float);
on integer / exactly representable data it is bit-identical too.

numba is optional: set G1_REMAT_NO_NUMBA=1 (or uninstall numba) to run the pure Python paths.
The module has no side effects at import.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Callable, Optional, Sequence

import numpy as np

try:  # optional accelerator
    if os.environ.get("G1_REMAT_NO_NUMBA"):
        raise ImportError("numba disabled by G1_REMAT_NO_NUMBA")
    import numba  # type: ignore

    HAVE_NUMBA = True
except Exception:  # pragma: no cover - exercised only without numba
    numba = None
    HAVE_NUMBA = False

INF = math.inf
R, Q, X = 0, 1, 2

__all__ = [
    "Instance", "make_instance", "make_class_instance", "make_periodic_instance",
    "class_arrays", "random_instance", "evaluate", "peak_formula", "simulate_peak",
    "check_H", "solve_bruteforce", "solve_pareto_dp", "solve_table_dp",
    "solve_threshold_enum", "frontier", "frontier_value", "frontier_size_bound",
    "greedy_density", "store_in_order", "pattern_string", "pass_strings", "is_monotone",
    "canonicalize", "canonical_choice_order", "threshold_config_count",
    "closed_form_two_choice", "predict_costs", "select_solver", "solve",
    "HAVE_NUMBA", "R", "Q", "X",
]


# =============================================================================================
# Instance type and constructors
# =============================================================================================
@dataclass
class Instance:
    cls: np.ndarray                 # (N,)  class id of every stage, 0..K-1
    m: np.ndarray                   # (N,C) persistent bytes
    a: np.ndarray                   # (N,C) stage peak = max(fwd, bwd)
    t: np.ndarray                   # (N,C) time penalty
    e: np.ndarray                   # (N,C) squared error
    M: np.ndarray                   # (N,)  M_i = M_max - U_i
    E_max: float = INF
    U: Optional[np.ndarray] = None  # (N,)
    M_max: Optional[float] = None
    fwd: Optional[np.ndarray] = None  # (N,C) forward footprint (optional)
    bwd: Optional[np.ndarray] = None  # (N,C) backward footprint (optional)
    names: str = "RQX"
    meta: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return int(self.m.shape[0])

    @property
    def C(self) -> int:
        return int(self.m.shape[1])

    @property
    def K(self) -> int:
        return int(self.cls.max()) + 1 if self.cls.size else 0

    def with_budget(self, M_max=None, E_max=None) -> "Instance":
        """Copy with a new memory budget (M_i = M_max - U_i) and/or precision budget."""
        out = replace(self, meta=dict(self.meta))
        if M_max is not None:
            out.M_max = float(M_max)
            out.M = float(M_max) - self.U
        if E_max is not None:
            out.E_max = float(E_max)
        return out


def make_instance(cls, m, a=None, t=None, e=None, M=None, E_max=INF, U=None, M_max=None,
                  fwd=None, bwd=None, names=None, meta=None) -> Instance:
    """Generic constructor.  Give either `a` or both `fwd` and `bwd` (then a = max(fwd, bwd)).
    Give either `M` (per-stage budgets) or `M_max` with `U`."""
    m = np.atleast_2d(np.asarray(m, dtype=np.float64))
    N, C = m.shape
    cls = np.asarray(cls, dtype=np.int64).reshape(N)
    if fwd is not None:
        fwd = np.asarray(fwd, dtype=np.float64).reshape(N, C)
        bwd = np.asarray(bwd, dtype=np.float64).reshape(N, C)
        if a is None:
            a = np.maximum(fwd, bwd)
    a = np.asarray(a, dtype=np.float64).reshape(N, C)
    t = np.zeros((N, C)) if t is None else np.asarray(t, dtype=np.float64).reshape(N, C)
    e = np.zeros((N, C)) if e is None else np.asarray(e, dtype=np.float64).reshape(N, C)
    if M is not None:
        M = np.asarray(M, dtype=np.float64).reshape(N)
        if U is None:
            M_max = float(M.max()) if M_max is None else float(M_max)
            U = M_max - M
        else:
            U = np.asarray(U, dtype=np.float64).reshape(N)
    else:
        U = np.zeros(N) if U is None else np.asarray(U, dtype=np.float64).reshape(N)
        M_max = INF if M_max is None else float(M_max)
        M = M_max - U
    if names is None:
        names = "RQX" if C == 3 else ("RX" if C == 2 else "".join(chr(65 + j) for j in range(C)))
    return Instance(cls=cls, m=m, a=a, t=t, e=e, M=M, E_max=float(E_max), U=U,
                    M_max=None if M_max is None else float(M_max), fwd=fwd, bwd=bwd,
                    names=names, meta=dict(meta or {}))


def class_arrays(p: dict) -> dict:
    """Per-class (m, fwd, bwd, a, t, e) from either raw arrays or the default physical model.

    Raw form: keys 'm', 'a' (or 'fwd' and 'bwd'), optional 't', 'e'.
    Physical form (all optional except s, c): s = activation bytes, c = recompute time,
    d = dequantisation time, eps2 = squared quantisation error, wf / wb / wr = forward / backward
    / recompute workspace (wr defaults to wf), ck = input-checkpoint bytes kept by R:
        m   = [ck, s/2, s]
        fwd = [ck + wf + s,           wf + s + s/2,   wf + s]
        bwd = [ck + s + max(wr, wb),  s/2 + s + wb,   s + wb]
        t   = [c, d, 0],  e = [0, eps2, 0].
    In this model a >= m always and (for ck <= s/2) the net transient a - m is non-increasing in
    m, i.e. hypothesis H3 holds automatically.
    """
    if "m" in p:
        m = np.asarray(p["m"], dtype=np.float64)
        if "fwd" in p:
            fwd = np.asarray(p["fwd"], dtype=np.float64)
            bwd = np.asarray(p["bwd"], dtype=np.float64)
            a = np.maximum(fwd, bwd)
        else:
            a = np.asarray(p["a"], dtype=np.float64)
            fwd = bwd = a
        t = np.asarray(p.get("t", np.zeros_like(m)), dtype=np.float64)
        e = np.asarray(p.get("e", np.zeros_like(m)), dtype=np.float64)
    else:
        s = float(p["s"]); c = float(p["c"])
        d = float(p.get("d", 0.0)); eps2 = float(p.get("eps2", 0.0))
        wf = float(p.get("wf", 0.0)); wb = float(p.get("wb", 0.0))
        wr = float(p.get("wr", wf)); ck = float(p.get("ck", 0.0))
        m = np.array([ck, s / 2, s])
        fwd = np.array([ck + wf + s, wf + s + s / 2, wf + s])
        bwd = np.array([ck + s + max(wr, wb), s / 2 + s + wb, s + wb])
        a = np.maximum(fwd, bwd)
        t = np.array([c, d, 0.0])
        e = np.array([0.0, eps2, 0.0])
    return dict(m=m, fwd=fwd, bwd=bwd, a=a, t=t, e=e)


def _resolve_U(U, N):
    if U is None:
        return np.zeros(N)
    if callable(U):
        return np.array([float(U(i)) for i in range(N)], dtype=np.float64)
    U = np.asarray(U, dtype=np.float64)
    if U.ndim == 0:
        return np.full(N, float(U))
    return U.reshape(N)


def make_class_instance(classes, class_params, M_max=None, U=None, E_max=INF, meta=None) -> Instance:
    """Chain whose stage i has class classes[i]; class_params[k] is a dict for class_arrays().
    U may be None (0), a scalar, an array of length N, or a callable U(i) (0-based position)."""
    classes = np.asarray(classes, dtype=np.int64)
    N = classes.size
    arrs = [class_arrays(p) for p in class_params]
    pick = lambda key: np.stack([arrs[k][key] for k in classes]) if N else np.zeros((0, 3))
    return make_instance(classes, pick("m"), a=None, t=pick("t"), e=pick("e"), E_max=E_max,
                         U=_resolve_U(U, N), M_max=M_max, fwd=pick("fwd"), bwd=pick("bwd"),
                         meta=meta)


def make_periodic_instance(prefix_classes, block_classes, P, suffix_classes, class_params,
                           M_max=None, U_fn=None, E_max=INF) -> Instance:
    """Unroll `prefix | (block) x P | suffix`.  Pass p of loop stage l is a distinct chain
    position with the same class (hence identical cost parameters)."""
    prefix_classes = list(prefix_classes); block_classes = list(block_classes)
    suffix_classes = list(suffix_classes)
    classes = prefix_classes + block_classes * int(P) + suffix_classes
    meta = dict(periodic=dict(prefix=len(prefix_classes), L=len(block_classes), P=int(P),
                              suffix=len(suffix_classes)))
    return make_class_instance(classes, class_params, M_max=M_max, U=U_fn, E_max=E_max, meta=meta)


def random_instance(rng, N, K, *, H2=True, H3=True, integer=True, natural=False,
                    distinct_m=False, a_ge_m=True, H2prime=False, e_mode="random",
                    budget_frac=None, vmax=8, n_choices=3) -> Instance:
    """Random class-structured instance (H1 holds by construction).

    H2       : U non-decreasing (M_i non-increasing) if True, arbitrary U otherwise.
    H3       : net transient a - m sorted non-increasing along increasing m if True, random otherwise.
    H2prime  : a non-decreasing in m with increments <= those of m (then H3 holds as well).
    natural  : t = [c, d, 0] with c > d > 0 and e = [0, eps, 0] (C = 3), else arbitrary t, e >= 0.
    integer  : integer-valued data (exact arithmetic) or generic reals.
    a_ge_m   : if False, a is drawn independently of m (a < m possible; used to break T1).
    e_mode   : 'active', 'inactive' or 'random'.
    """
    C = n_choices
    cls = rng.integers(0, K, size=N)
    draw = (lambda n: rng.integers(0, vmax + 1, size=n).astype(float)) if integer else \
        (lambda n: rng.random(n) * vmax)
    cm = np.zeros((K, C)); ca = np.zeros((K, C)); ct = np.zeros((K, C)); ce = np.zeros((K, C))
    for k in range(K):
        if distinct_m and integer:
            mk = np.sort(rng.choice(np.arange(0, vmax + C + 1), size=C, replace=False)).astype(float)
        else:
            mk = np.sort(draw(C))
        if rng.random() < 0.5:
            mk[0] = 0.0
        if H2prime:
            ak = np.zeros(C); ak[0] = mk[0] + draw(1)[0]
            for j in range(1, C):
                gap = mk[j] - mk[j - 1]
                ak[j] = ak[j - 1] + (float(rng.integers(0, int(gap) + 1)) if integer else rng.random() * gap)
        elif not a_ge_m:
            ak = draw(C) * 1.5 if not integer else rng.integers(0, 2 * vmax + 1, size=C).astype(float)
        else:
            net = draw(C)
            if H3:
                net = np.sort(net)[::-1]
            ak = mk + net
        if natural and C == 3:
            c = 2.0 + draw(1)[0]; d = (float(rng.integers(1, int(c))) if integer else rng.random() * c)
            tk = np.array([c, d, 0.0]); ek = np.array([0.0, 1.0 + (float(rng.integers(0, 3)) if integer else rng.random() * 2), 0.0])
        else:
            tk = draw(C)
            ek = rng.integers(0, 4, size=C).astype(float) if integer else rng.random(C) * 3
        cm[k], ca[k], ct[k], ce[k] = mk, ak, tk, ek
    if H2:
        U = np.cumsum(rng.integers(0, 3, size=N).astype(float) if integer else rng.random(N) * 2)
    else:
        U = rng.integers(0, 2 * vmax + 1, size=N).astype(float) if integer else rng.random(N) * 2 * vmax
    m = cm[cls]; a = ca[cls]; t = ct[cls]; e = ce[cls]
    # budget between a necessary lower bound and the store-everything peak
    hi = float(np.max(U + np.concatenate(([0.0], np.cumsum(m.max(axis=1))[:-1])) + a.max(axis=1))) if N else 0.0
    lo = float(np.max(U + a.min(axis=1))) if N else 0.0
    frac = rng.uniform(-0.05, 1.05) if budget_frac is None else budget_frac
    M_max = lo + frac * (hi - lo)
    if integer:
        M_max = float(math.floor(M_max))
    emax_tot = float(e.max(axis=1).sum()) if N else 0.0
    emin_tot = float(e.min(axis=1).sum()) if N else 0.0
    if e_mode == "inactive" or (e_mode == "random" and rng.random() < 0.35):
        E_max = INF
    else:
        E_max = emin_tot + rng.uniform(-0.05, 0.8) * (emax_tot - emin_tot)
        if integer:
            E_max = float(math.floor(E_max))
    return make_instance(cls, m, a=a, t=t, e=e, E_max=E_max, U=U, M_max=M_max)


# =============================================================================================
# Evaluation, T1 formula and the literal timeline simulator
# =============================================================================================
def evaluate(inst: Instance, y) -> dict:
    """Left-to-right binary64 evaluation of an assignment (the reference arithmetic)."""
    m = inst.m.tolist(); a = inst.a.tolist(); t = inst.t.tolist(); e = inst.e.tolist()
    M = inst.M.tolist()
    P = 0.0; E = 0.0; T = 0.0; ok = True
    for i in range(inst.N):
        yi = int(y[i])
        if not (P + a[i][yi] <= M[i]):
            ok = False
        P = P + m[i][yi]; E = E + e[i][yi]; T = T + t[i][yi]
    if not (E <= inst.E_max):
        ok = False
    return dict(feasible=ok, cost=T, E=E, P=P)


def _exact(v):
    return Fraction(float(v))


def peak_formula(inst: Instance, y, exact: bool = False):
    """Right-hand side of T1:  max_i [ U_i + P_{i-1}(y) + a_i(y_i) ]."""
    conv = _exact if exact else float
    P = conv(0.0); best = None
    for i in range(inst.N):
        yi = int(y[i])
        v = conv(inst.U[i]) + P + conv(inst.a[i, yi])
        best = v if best is None or v > best else best
        P = P + conv(inst.m[i, yi])
    return best if best is not None else conv(0.0)


def simulate_peak(inst: Instance, y, exact: bool = True, return_trace: bool = False):
    """Event-level heap simulation of the forward + backward timeline.  Returns the true peak.

    A dictionary of live blocks is maintained literally; the live total is the running sum of
    block sizes and the peak is sampled after every event.  No prefix sum and no closed formula
    is used.  Events:

      forward(i), i = 0..N-1
        1. resize block 'U' to U_i                 (decision-independent bytes of stage i)
        2. alloc  ('fwd', i) of fwd_i(y_i) bytes   (whole forward footprint of the stage,
                                                    including what it is going to keep)
        3. end of forward(i): ('fwd', i) is replaced by the persistent block ('keep', i)
           of m_i(y_i) bytes
      backward(i), i = N-1..0
        4. resize block 'U' to U_i
        5. ('keep', i) is replaced by the backward footprint ('bwd', i) of bwd_i(y_i) bytes
        6. end of backward(i): free ('bwd', i)

    fwd / bwd default to a when the instance does not provide them separately.
    exact=True runs in exact rational arithmetic (fractions.Fraction of the binary64 inputs).
    """
    conv = _exact if exact else float
    fwd = inst.fwd if inst.fwd is not None else inst.a
    bwd = inst.bwd if inst.bwd is not None else inst.a
    heap = {}
    state = {"live": conv(0.0), "peak": conv(0.0)}
    trace = []

    def _event(tag):
        if state["live"] > state["peak"]:
            state["peak"] = state["live"]
        if return_trace:
            trace.append((tag, state["live"]))

    def alloc(name, size, tag):
        assert name not in heap
        heap[name] = size
        state["live"] = state["live"] + size
        _event(tag)

    def free(name, tag):
        state["live"] = state["live"] - heap.pop(name)
        _event(tag)

    def replace_block(old, new, size, tag):  # atomic realloc
        state["live"] = state["live"] - heap.pop(old)
        heap[new] = size
        state["live"] = state["live"] + size
        _event(tag)

    def resize(name, size, tag):
        state["live"] = state["live"] - heap.get(name, conv(0.0))
        heap[name] = size
        state["live"] = state["live"] + size
        _event(tag)

    N = inst.N
    for i in range(N):
        yi = int(y[i])
        resize("U", conv(inst.U[i]), ("U", "fwd", i))
        alloc(("fwd", i), conv(fwd[i, yi]), ("fwd-start", i))
        replace_block(("fwd", i), ("keep", i), conv(inst.m[i, yi]), ("fwd-end", i))
    for i in range(N - 1, -1, -1):
        yi = int(y[i])
        resize("U", conv(inst.U[i]), ("U", "bwd", i))
        replace_block(("keep", i), ("bwd", i), conv(bwd[i, yi]), ("bwd-start", i))
        free(("bwd", i), ("bwd-end", i))
    assert set(heap) <= {"U"}, "leaked blocks"
    peak = state["peak"]
    return (peak, trace) if return_trace else peak


# =============================================================================================
# Hypotheses of T3
# =============================================================================================
def check_H(inst: Instance) -> dict:
    """Report H1, H2, H3 of T3 (plus weaker / alternative conditions used in the report).

    H1  stages of one class share (m, a, t, e).
    H2  M_i non-increasing in i.
    H3  for every stage and every pair of choices with m(y) < m(y'):  a(y) - m(y) >= a(y') - m(y').
    H2_within_class   M_i non-increasing along the positions of each class (weaker than H2).
    H2prime           a(y) <= a(y') whenever m(y) < m(y')  (alternative to H2).
    H1m               stages of one class share (m, t, e) (a may differ).
    b_monotone        U_i + a_i(y) non-decreasing along the positions of each class, for all y
                      (H1 + H2_within_class imply it; it is what the exchange argument uses).
    a_ge_m            a >= m everywhere (needed for T1).
    """
    N, C = inst.N, inst.C
    cls = inst.cls
    # M_i = M_max - U_i; use -U_i when the budget is infinite so that the answer does not depend on it
    Mref = inst.M if (np.all(np.isfinite(inst.M)) or inst.U is None) else -inst.U
    H1 = True; H1m = True; H2w = True; bmono = True
    for k in np.unique(cls):
        pos = np.flatnonzero(cls == k)
        for arr in (inst.m, inst.t, inst.e):
            if not np.all(arr[pos] == arr[pos[0]]):
                H1 = False; H1m = False
        if not np.all(inst.a[pos] == inst.a[pos[0]]):
            H1 = False
        if np.any(np.diff(Mref[pos]) > 0):
            H2w = False
        b = inst.a[pos] - Mref[pos][:, None]            # = a + U - M_max
        if np.any(np.diff(b, axis=0) < 0):
            bmono = False
    H2 = bool(np.all(np.diff(Mref) <= 0))
    net = inst.a - inst.m
    H3 = True; H2p = True
    for y in range(C):
        for y2 in range(C):
            lt = inst.m[:, y] < inst.m[:, y2]
            if np.any(lt & (net[:, y] < net[:, y2])):
                H3 = False
            if np.any(lt & (inst.a[:, y] > inst.a[:, y2])):
                H2p = False
    return dict(H1=bool(H1), H2=H2, H3=bool(H3), H2_within_class=bool(H2w), H2prime=bool(H2p),
                H1m=bool(H1m), b_monotone=bool(bmono), a_ge_m=bool(np.all(inst.a >= inst.m)))


# =============================================================================================
# Brute force
# =============================================================================================
def solve_bruteforce(inst: Instance, max_states: int = 3 ** 14) -> dict:
    """Full C^N enumeration (vectorised, no pruning).  The memory constraint is tested at every
    stage, the precision budget once at the end."""
    N, C = inst.N, inst.C
    if C ** N > max_states:
        raise ValueError(f"brute force limited to C^N <= {max_states}")
    P = np.zeros(1); E = np.zeros(1); T = np.zeros(1); ok = np.ones(1, dtype=bool)
    for i in range(N):
        ok = (ok[:, None] & (P[:, None] + inst.a[i][None, :] <= inst.M[i])).ravel()
        P = (P[:, None] + inst.m[i][None, :]).ravel()
        E = (E[:, None] + inst.e[i][None, :]).ravel()
        T = (T[:, None] + inst.t[i][None, :]).ravel()
    ok &= E <= inst.E_max
    stats = dict(states=int(C ** N), ops=int(sum(C ** (i + 1) for i in range(N))),
                 n_feasible=int(ok.sum()), peak_bytes=int(C ** N * 25 * 2))
    if not ok.any():
        return dict(status="infeasible", cost=INF, y=None, stats=stats)
    Tm = np.where(ok, T, INF)
    j = int(np.argmin(Tm))
    y = np.zeros(N, dtype=np.int64)
    r = j
    for i in range(N - 1, -1, -1):
        y[i] = r % C
        r //= C
    return dict(status="optimal", cost=float(Tm[j]), y=y, stats=stats)


# =============================================================================================
# Skyline kernels (dominance pruning)
# =============================================================================================
def _sweep3_fenwick(zr, c, nz, tree, keep):
    """3-D skyline sweep.  Points are sorted lexicographically by (p, z, c); zr[i] is the rank of
    z[i] among the distinct z values (0..nz-1).  A Fenwick tree over z-ranks stores prefix minima
    of c over the points seen so far, so keep[i] = 1 iff no earlier point has z' <= z and
    c' <= c.  O(n log nz), no element shifting.  Works on numpy arrays (numba) and on lists."""
    n = len(c)
    kept = 0
    for i in range(n):
        ci = c[i]
        j = zr[i] + 1
        dominated = False
        while j > 0:
            if tree[j] <= ci:
                dominated = True
                break
            j -= j & (-j)
        if dominated:
            continue
        keep[i] = 1
        kept += 1
        j = zr[i] + 1
        while j <= nz:
            if ci < tree[j]:
                tree[j] = ci
            j += j & (-j)
    return kept


def _bnl_arr(pts):
    """Block-nested-loop skyline for rows sorted lexicographically (any dimension d >= 2)."""
    n = pts.shape[0]
    d = pts.shape[1]
    keep = np.zeros(n, dtype=np.bool_)
    kidx = np.empty(n, dtype=np.int64)
    nk = 0
    for i in range(n):
        dom = False
        jj = nk - 1
        while jj >= 0:
            j = kidx[jj]
            ok = True
            for q in range(1, d):
                if pts[j, q] > pts[i, q]:
                    ok = False
                    break
            if ok:
                dom = True
                break
            jj -= 1
        if not dom:
            keep[i] = True
            kidx[nk] = i
            nk += 1
    return keep


def _bnl_py(pts):
    n, d = pts.shape
    keep = np.zeros(n, dtype=np.bool_)
    kept = np.empty((n, d - 1)); nk = 0
    for i in range(n):
        row = pts[i, 1:]
        if nk and bool(np.any(np.all(kept[:nk] <= row, axis=1))):
            continue
        keep[i] = True
        kept[nk] = row; nk += 1
    return keep


if HAVE_NUMBA:
    _sweep3_jit = numba.njit(cache=True, nogil=True)(_sweep3_fenwick)
    _bnl_jit = numba.njit(cache=True, nogil=True)(_bnl_arr)
else:  # pragma: no cover
    _sweep3_jit = None
    _bnl_jit = None

FORCE_PYTHON = False  # set True to exercise the pure Python kernels even when numba is present


def _use_jit():
    return HAVE_NUMBA and not FORCE_PYTHON


def _skyline(cols):
    """Indices of the non-dominated rows (all coordinates: smaller is better; exact duplicates
    are collapsed to one representative).  cols = [c0, c1, ..., c_{d-1}] 1-D float arrays."""
    d = len(cols)
    n = cols[0].shape[0]
    if n <= 1:
        return np.arange(n)
    order = np.lexsort(tuple(cols[::-1]))            # primary key cols[0], ..., last key cols[-1]
    if d == 2:
        c = cols[1][order]
        keep = np.empty(n, dtype=bool)
        keep[0] = True
        keep[1:] = c[1:] < np.minimum.accumulate(c)[:-1]
    elif d == 3:
        uz, zr = np.unique(cols[1][order], return_inverse=True)
        nz = int(uz.size)
        c = np.ascontiguousarray(cols[2][order])
        if _use_jit():
            keep8 = np.zeros(n, dtype=np.uint8)
            _sweep3_jit(np.ascontiguousarray(zr.astype(np.int64)), c, nz, np.full(nz + 1, np.inf), keep8)
            keep = keep8.astype(bool)
        else:
            kl = [0] * n
            _sweep3_fenwick(zr.tolist(), c.tolist(), nz, [INF] * (nz + 1), kl)
            keep = np.array(kl, dtype=bool)
    else:
        pts = np.ascontiguousarray(np.stack([col[order] for col in cols], axis=1))
        keep = _bnl_jit(pts) if _use_jit() else _bnl_py(pts)
    return order[keep]


# =============================================================================================
# Pareto-list DP (T2a) and the one-pass value function
# =============================================================================================
def _e_active(inst: Instance) -> bool:
    """False iff the precision budget can never bind (then E is dropped from the state)."""
    if not math.isfinite(inst.E_max):
        return False
    tot = 0.0
    for v in inst.e.max(axis=1).tolist():
        tot = tot + v
    return not (tot <= inst.E_max)


def _pareto_dp(inst: Instance, mode: str, want_assignment: bool, M_cap=None, time_budget=None):
    N, C = inst.N, inst.C
    deadline = None if time_budget is None else time.perf_counter() + float(time_budget)
    useE = _e_active(inst)
    Emax = inst.E_max
    frontier_mode = mode == "frontier"
    P = np.zeros(1); E = np.zeros(1); H = np.full(1, -INF); Cst = np.zeros(1)
    pars = []; chs = []
    sizes = np.zeros(N, dtype=np.int64)
    n_cand = 0; peak_cand = 0
    ncols = 2 + int(useE) + int(frontier_mode)
    feasible = True
    for i in range(N):
        if deadline is not None and time.perf_counter() > deadline:
            feasible = None                                   # aborted
            break
        cP = []; cE = []; cH = []; cC = []; cpar = []; cch = []
        Mi = inst.M[i]; Ui = inst.U[i] if frontier_mode else 0.0
        for y in range(C):
            ay = inst.a[i, y]
            if not math.isfinite(ay):
                continue
            load = P + ay
            if frontier_mode:
                Hn = np.maximum(H, Ui + load)
                mask = np.ones(P.shape[0], dtype=bool) if M_cap is None else (Hn <= M_cap)
            else:
                mask = load <= Mi
            if useE:
                En = E + inst.e[i, y]
                mask &= En <= Emax
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                continue
            cP.append(P[idx] + inst.m[i, y])
            cC.append(Cst[idx] + inst.t[i, y])
            if useE:
                cE.append(En[idx])
            if frontier_mode:
                cH.append(Hn[idx])
            if want_assignment:
                cpar.append(idx.astype(np.int32)); cch.append(np.full(idx.size, y, dtype=np.int8))
        if not cP:
            feasible = False
            break
        P = np.concatenate(cP); Cst = np.concatenate(cC)
        cols = [P]
        if useE:
            E = np.concatenate(cE); cols.append(E)
        if frontier_mode:
            H = np.concatenate(cH); cols.append(H)
        cols.append(Cst)
        n_cand += P.size; peak_cand = max(peak_cand, P.size)
        keep = _skyline(cols)
        P = P[keep]; Cst = Cst[keep]
        if useE:
            E = E[keep]
        if frontier_mode:
            H = H[keep]
        if want_assignment:
            pars.append(np.concatenate(cpar)[keep]); chs.append(np.concatenate(cch)[keep])
        sizes[i] = P.size
    sum_f = int(sizes.sum())
    stats = dict(max_frontier=int(sizes.max()) if N else 1, sum_frontier=sum_f,
                 n_candidates=int(n_cand), frontier_sizes=sizes, e_active=useE, state_dim=ncols,
                 # model: candidate arrays (ncols float64 + parent int32 + choice int8), the sort
                 # permutation (int64), plus back-pointers (5 bytes per surviving state)
                 peak_bytes=int(peak_cand * (8 * ncols + 8 + 5) + (5 * sum_f if want_assignment else 0)))
    return feasible, P, E, H, Cst, pars, chs, stats


def solve_pareto_dp(inst: Instance, want_assignment: bool = True, time_budget=None) -> dict:
    """Exact Pareto-list DP over prefixes with state (P, E, cost) and dominance pruning
    (smaller P, smaller E, smaller cost dominate).  Exact for arbitrary real data.
    Returns status, cost, y, and stats (max_frontier, sum_frontier, frontier_sizes, ...).
    The returned optimum is an arbitrary one (generally NOT in the T3 normal form; apply
    canonicalize()).  time_budget (seconds): give up with status 'aborted' when exceeded."""
    feasible, P, E, H, Cst, pars, chs, stats = _pareto_dp(inst, "budget", want_assignment,
                                                          time_budget=time_budget)
    if feasible is None:
        return dict(status="aborted", cost=float("nan"), y=None, stats=stats)
    if not feasible:
        return dict(status="infeasible", cost=INF, y=None, stats=stats)
    j = int(np.argmin(Cst))
    cost = float(Cst[j])
    y = None
    if want_assignment:
        y = np.zeros(inst.N, dtype=np.int64)
        for i in range(inst.N - 1, -1, -1):
            y[i] = chs[i][j]
            j = int(pars[i][j])
    return dict(status="optimal", cost=cost, y=y, stats=stats)


def frontier(inst: Instance, M_cap=None) -> dict:
    """Whole value function  M_max -> optimal cost  in ONE Pareto-DP pass.

    The state is augmented by H = max_{j<=i} [U_j + P_{j-1} + a_j(y_j)] (the budget the prefix
    needs) and pruned by dominance in (P, [E], H, cost).  Returns breakpoints
    [(M_0, c_0), (M_1, c_1), ...] with M increasing and c strictly decreasing:
    V(M_max) = c_j for M_j <= M_max < M_{j+1}, infeasible for M_max < M_0.  E_max is the
    instance's.  Breakpoints are exact when U + P + a is exactly representable (e.g. integer
    data); otherwise they agree with solve_pareto_dp up to the rounding of M_max - U_i.
    """
    feasible, P, E, H, Cst, _, _, stats = _pareto_dp(inst, "frontier", False, M_cap=M_cap)
    if not feasible:
        return dict(breakpoints=[], stats=stats)
    order = np.lexsort((Cst, H))
    Hs = H[order]; Cs = Cst[order]
    bps = []
    best = INF
    for h, c in zip(Hs.tolist(), Cs.tolist()):
        if c < best:
            best = c
            bps.append((h, c))
    return dict(breakpoints=bps, stats=stats)


def frontier_value(breakpoints, M_max) -> float:
    """Evaluate the step function returned by frontier()."""
    val = INF
    for h, c in breakpoints:
        if h <= M_max:
            val = c
        else:
            break
    return val


def frontier_size_bound(inst: Instance) -> list:
    """T2(c): per-prefix bound prod_k C(n_k(i) + C - 1, C - 1) (exact Python ints)."""
    C = inst.C
    counts = {}
    out = []
    for k in inst.cls.tolist():
        counts[k] = counts.get(k, 0) + 1
        b = 1
        for n in counts.values():
            b *= math.comb(n + C - 1, C - 1)
        out.append(b)
    return out


# =============================================================================================
# Integer pseudo-polynomial table DP (T2b)
# =============================================================================================
def _table_dims(inst: Instance):
    """Geometry of the integer table: (mi, ei, gP, gE, W, EW, useE) with P = p * gP, E = q * gE
    (gP, gE = gcd of all m, resp. e, entries), or None when the data are not integer.
    W = 0 signals an instance that is infeasible for trivial reasons."""
    N = inst.N
    m = inst.m; e = inst.e
    mi = np.rint(m).astype(np.int64)
    if not (np.all(m == mi) and np.all(mi >= 0)):
        return None
    useE = _e_active(inst)
    if useE:
        ei = np.rint(e).astype(np.int64)
        if not (np.all(e == ei) and np.all(ei >= 0)):
            return None
    else:
        ei = np.zeros_like(mi)
    gP = int(np.gcd.reduce(mi.reshape(-1))) if N else 1
    gP = gP or 1
    gE = int(np.gcd.reduce(ei.reshape(-1))) if N else 1
    gE = gE or 1
    live_cap = float(np.max(inst.M - inst.a.min(axis=1))) if N else 0.0
    if live_cap < 0 or (useE and inst.E_max < 0):
        return mi // gP, ei // gE, gP, gE, 0, 0, useE
    tot = int(mi.max(axis=1).sum()) if N else 0
    pcap = min(tot, int(math.floor(min(live_cap, 2.0 ** 62))) + int(mi.max() if N else 0))
    W = pcap // gP + 1
    EW = int(math.floor(inst.E_max)) // gE + 1 if useE else 1
    return mi // gP, ei // gE, gP, gE, W, EW, useE


def solve_table_dp(inst: Instance, want_assignment: bool = True) -> dict:
    """Table DP f[i][P][E] = min cost of a feasible prefix with persistent sum exactly P and error
    sum exactly E (T2b).  Requires integer m and (if the precision budget can bind) integer e;
    a, M, t, E_max may be arbitrary reals.  P and E are indexed in units of gcd(m) and gcd(e)."""
    N, C = inst.N, inst.C
    dims = _table_dims(inst)
    if dims is None:
        raise ValueError("table DP needs non-negative integer m (and integer e when the budget can bind)")
    mq, eq, gP, gE, W, EW, useE = dims
    if W == 0:
        return dict(status="infeasible", cost=INF, y=None, stats=dict(cells=0, cell_updates=0, peak_bytes=0))
    f = np.full((W, EW), INF); f[0, 0] = 0.0
    ch = np.full((N, W, EW), -1, dtype=np.int8) if want_assignment else None
    updates = 0
    for i in range(N):
        g = np.full((W, EW), INF)
        Mi = float(inst.M[i])
        for y in range(C):
            ay = float(inst.a[i, y])
            if not math.isfinite(ay):
                continue
            d = Mi - ay
            if not (d >= 0):
                continue
            pmax = int(min(math.floor(d / gP), W))
            while pmax + 1 < W and (float((pmax + 1) * gP) + ay <= Mi):   # match fl(P + a) <= M exactly
                pmax += 1
            while pmax >= 0 and not (float(pmax * gP) + ay <= Mi):
                pmax -= 1
            my = int(mq[i, y]); ey = int(eq[i, y])
            npv = min(pmax + 1, W - my); nev = EW - ey
            if npv <= 0 or nev <= 0:
                continue
            src = f[:npv, :nev] + inst.t[i, y]
            dst = g[my:my + npv, ey:ey + nev]
            updates += npv * nev
            if want_assignment:
                better = src < dst
                np.copyto(dst, src, where=better)
                np.copyto(ch[i, my:my + npv, ey:ey + nev], np.int8(y), where=better)
            else:
                np.minimum(dst, src, out=dst)
        f = g
    stats = dict(cells=int(W * EW), W=int(W), EW=int(EW), gcd_P=gP, gcd_E=gE, cell_updates=int(updates),
                 e_active=useE, peak_bytes=int(2 * W * EW * 8 + (N * W * EW if want_assignment else 0)))
    j = int(np.argmin(f))
    cost = float(f.flat[j])
    if not math.isfinite(cost):
        return dict(status="infeasible", cost=INF, y=None, stats=stats)
    y = None
    if want_assignment:
        p, q = divmod(j, EW)
        y = np.zeros(N, dtype=np.int64)
        for i in range(N - 1, -1, -1):
            yi = int(ch[i, p, q])
            y[i] = yi
            p -= int(mq[i, yi]); q -= int(eq[i, yi])
    return dict(status="optimal", cost=cost, y=y, stats=stats)


# =============================================================================================
# Threshold (monotone per-class) enumeration (T3 / T4)
# =============================================================================================
def _thr_kernel(K, N, C, pos_flat, pos_off, comp_flat, comp_off, ncomp, order_flat,
                m, a, t, e, M, Emax, y, idx, best_idx):
    for k in range(K):
        idx[k] = 0
    for k in range(K):
        base = comp_off[k] + idx[k] * C
        p = pos_off[k]
        for j in range(C):
            chv = order_flat[k * C + j]
            cnt = comp_flat[base + j]
            for _ in range(cnt):
                y[pos_flat[p]] = chv
                p += 1
    best = np.inf
    found = 0
    nfeas = 0
    nconf = 0
    nsteps = 0
    while True:
        nconf += 1
        P = 0.0
        E = 0.0
        T = 0.0
        ok = True
        for i in range(N):
            q = i * C + y[i]
            nsteps += 1
            if not (P + a[q] <= M[i]):
                ok = False
                break
            P = P + m[q]
            E = E + e[q]
            T = T + t[q]
        if ok and E <= Emax:
            nfeas += 1
            if T < best:
                best = T
                found = 1
                for k in range(K):
                    best_idx[k] = idx[k]
        k = 0
        while k < K:
            idx[k] += 1
            if idx[k] < ncomp[k]:
                break
            idx[k] = 0
            k += 1
        if k == K:
            break
        for kk in range(k + 1):
            base = comp_off[kk] + idx[kk] * C
            p = pos_off[kk]
            for j in range(C):
                chv = order_flat[kk * C + j]
                cnt = comp_flat[base + j]
                for _ in range(cnt):
                    y[pos_flat[p]] = chv
                    p += 1
    return best, found, nfeas, nconf, nsteps


_thr_kernel_jit = numba.njit(cache=True, nogil=True)(_thr_kernel) if HAVE_NUMBA else None


def _compositions(n: int, C: int):
    """All (c_0..c_{C-1}) >= 0 with sum n."""
    if C == 1:
        return [(n,)]
    out = []
    for c0 in range(n, -1, -1):
        for rest in _compositions(n - c0, C - 1):
            out.append((c0,) + rest)
    return out


def canonical_choice_order(inst: Instance) -> np.ndarray:
    """Per class, the order in which choices appear along the chain in a monotone configuration:
    sorted by (m ascending, a descending, t, e), read from the first stage of the class."""
    K, C = inst.K, inst.C
    order = np.zeros((K, C), dtype=np.int64)
    for k in range(K):
        pos = np.flatnonzero(inst.cls == k)
        if pos.size == 0:
            order[k] = np.arange(C)
            continue
        i0 = int(pos[0])
        order[k] = sorted(range(C), key=lambda yy: (inst.m[i0, yy], -inst.a[i0, yy],
                                                    inst.t[i0, yy], inst.e[i0, yy], yy))
    return order


def canonicalize(inst: Instance, y) -> np.ndarray:
    """T3 normal form of an assignment: inside every class the same multiset of choices, laid
    out by position in canonical order (m ascending; ties: a descending) -- R..R Q..Q X..X.
    Cost and E are unchanged; under H1-H3 the peak does not increase (exchange lemma)."""
    order = canonical_choice_order(inst)
    out = np.array(y, dtype=np.int64).copy()
    for k in range(inst.K):
        pos = np.flatnonzero(inst.cls == k)
        if pos.size == 0:
            continue
        rank = {int(ch): r for r, ch in enumerate(order[k])}
        vals = sorted((int(out[i]) for i in pos), key=lambda ch: rank[ch])
        out[pos] = vals
    return out


def threshold_config_count(inst: Instance) -> int:
    C = inst.C
    out = 1
    for k in range(inst.K):
        out *= math.comb(int(np.sum(inst.cls == k)) + C - 1, C - 1)
    return out


def solve_threshold_enum(inst: Instance, strict: bool = True, max_configs: Optional[int] = None) -> dict:
    """Enumerate only the monotone per-class configurations: class k with n_k stages gets counts
    (c_0, .., c_{C-1}) of its choices in canonical order (m ascending; ties: a descending) and
    they are laid out by position (R..R Q..Q X..X).  Each of the prod_k C(n_k+C-1, C-1)
    configurations gets an O(N) left-to-right feasibility walk (early exit).

    Optimal under H1-H3 (claim T3).  strict=True raises unless (m, t, e) are class-shared;
    the solver itself never checks H2/H3 -- call check_H() for that."""
    N, C, K = inst.N, inst.C, inst.K
    H = check_H(inst)
    if strict and not H["H1m"]:
        raise ValueError("threshold enumeration needs class-shared (m, t, e)")
    nconf = threshold_config_count(inst)
    if max_configs is None:
        max_configs = 200_000_000 if _use_jit() else 3_000_000
    if nconf > max_configs:
        raise ValueError(f"{nconf} monotone configurations exceed max_configs={max_configs}")
    order = canonical_choice_order(inst)
    pos = [np.flatnonzero(inst.cls == k) for k in range(K)]
    comps = [_compositions(int(p.size), C) for p in pos]
    pos_off = np.zeros(K + 1, dtype=np.int64); pos_off[1:] = np.cumsum([p.size for p in pos])
    pos_flat = np.concatenate(pos).astype(np.int64) if N else np.zeros(0, dtype=np.int64)
    ncomp = np.array([len(c) for c in comps], dtype=np.int64)
    comp_off = np.zeros(K, dtype=np.int64); comp_off[1:] = np.cumsum(ncomp[:-1] * C)
    comp_flat = np.array([v for cs in comps for c in cs for v in c], dtype=np.int64)
    order_flat = order.reshape(-1).astype(np.int64)
    args = (pos_flat, pos_off, comp_flat, comp_off, ncomp, order_flat,
            np.ascontiguousarray(inst.m.reshape(-1)), np.ascontiguousarray(inst.a.reshape(-1)),
            np.ascontiguousarray(inst.t.reshape(-1)), np.ascontiguousarray(inst.e.reshape(-1)),
            np.ascontiguousarray(inst.M))
    y = np.zeros(N, dtype=np.int64); idx = np.zeros(K, dtype=np.int64); best_idx = np.zeros(K, dtype=np.int64)
    if _use_jit():
        best, found, nfeas, nc, nsteps = _thr_kernel_jit(K, N, C, *args, float(inst.E_max), y, idx, best_idx)
    else:
        largs = [x.tolist() for x in args]
        yl = y.tolist(); il = idx.tolist(); bl = best_idx.tolist()
        best, found, nfeas, nc, nsteps = _thr_kernel(K, N, C, *largs, float(inst.E_max), yl, il, bl)
        best_idx = np.array(bl, dtype=np.int64)
    stats = dict(n_configs=int(nc), n_feasible=int(nfeas), n_steps=int(nsteps),
                 peak_bytes=int(8 * (N * (4 * C + 3) + comp_flat.size)))
    if not found:
        return dict(status="infeasible", cost=INF, y=None, stats=stats)
    ybest = np.zeros(N, dtype=np.int64)
    counts = []
    for k in range(K):
        comp = comps[k][int(best_idx[k])]
        counts.append(tuple(int(v) for v in comp))
        p = 0
        for j in range(C):
            for _ in range(comp[j]):
                ybest[pos[k][p]] = order[k, j]
                p += 1
    return dict(status="optimal", cost=float(best), y=ybest, stats=stats,
                counts=counts, order=order.tolist())


# =============================================================================================
# Heuristics (baselines for the benchmark, NOT exact)
# =============================================================================================
def _base_assignment(inst: Instance) -> np.ndarray:
    """All-'R': per stage the choice with the smallest persistent size (ties: smallest a)."""
    key = inst.m + 1e-300 * inst.a
    return np.argmin(key, axis=1).astype(np.int64)


def greedy_density(inst: Instance, tie: str = "late") -> dict:
    """Iterated greedy by density.  Start from all-R.  A move changes one stage to a choice
    with strictly smaller t; its density is (time saved) / (extra persistent bytes) (infinite if
    no extra bytes).  Repeatedly apply the feasible move of highest density (ties: larger saving,
    then latest / earliest position according to `tie`) until no feasible move is left."""
    N, C = inst.N, inst.C
    y = _base_assignment(inst)
    ev = evaluate(inst, y)
    if not ev["feasible"]:
        return dict(status="infeasible", cost=INF, y=None)
    rows = np.arange(N)
    while True:
        my = inst.m[rows, y]; ay = inst.a[rows, y]; ty = inst.t[rows, y]; ey = inst.e[rows, y]
        Pprev = np.concatenate(([0.0], np.cumsum(my)[:-1]))
        slack = inst.M - (Pprev + ay)
        suf = np.empty(N); suf[-1] = INF
        if N > 1:
            suf[:-1] = np.minimum.accumulate(slack[::-1])[::-1][1:]
        Etot = float(ey.sum())
        dt = ty[:, None] - inst.t
        dm = inst.m - my[:, None]
        ok = (dt > 0) & (Pprev[:, None] + inst.a <= inst.M[:, None]) & (dm <= suf[:, None] + 1e-9) \
            & (Etot - ey[:, None] + inst.e <= inst.E_max + 1e-9)
        if not ok.any():
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            dens = np.where(dm > 0, dt / np.where(dm > 0, dm, 1.0), INF)
        cand = np.argwhere(ok)
        posk = cand[:, 0] if tie == "late" else -cand[:, 0]
        order = np.lexsort((posk, dt[ok], dens[ok]))[::-1]
        applied = False
        for o in order:
            i, yy = int(cand[o, 0]), int(cand[o, 1])
            old = y[i]; y[i] = yy
            if evaluate(inst, y)["feasible"]:
                applied = True
                break
            y[i] = old
        if not applied:
            break
    ev = evaluate(inst, y)
    return dict(status="heuristic", cost=ev["cost"], y=y)


def store_in_order(inst: Instance, latest_first: bool = False) -> dict:
    """'Store earliest first' (default) / 'store latest first': start from all-R, visit the stages
    in chain order (or reversed), and give each stage its cheapest-time choice that keeps the
    whole assignment (remaining stages unchanged) feasible."""
    N, C = inst.N, inst.C
    y = _base_assignment(inst)
    if not evaluate(inst, y)["feasible"]:
        return dict(status="infeasible", cost=INF, y=None)
    seq = range(N - 1, -1, -1) if latest_first else range(N)
    for i in seq:
        cur = int(y[i])
        for yy in sorted(range(C), key=lambda q: (inst.t[i, q], inst.m[i, q])):
            if yy == cur or not (inst.t[i, yy] < inst.t[i, cur]):
                break
            y[i] = yy
            if evaluate(inst, y)["feasible"]:
                break
            y[i] = cur
    ev = evaluate(inst, y)
    return dict(status="heuristic", cost=ev["cost"], y=y)


# =============================================================================================
# Presentation helpers
# =============================================================================================
def _rle(chars) -> str:
    out = []
    prev = None; cnt = 0
    for ch in chars:
        if ch == prev:
            cnt += 1
        else:
            if prev is not None:
                out.append(f"{prev}^{cnt}" if cnt > 1 else prev)
            prev = ch; cnt = 1
    if prev is not None:
        out.append(f"{prev}^{cnt}" if cnt > 1 else prev)
    return " ".join(out)


def pattern_string(inst: Instance, y, class_names: Optional[Sequence[str]] = None) -> str:
    """Compact per-class pattern, e.g. 'A: R^5 Q^3 X^8 | B: R^2 X^14' (choices in chain order)."""
    parts = []
    for k in range(inst.K):
        pos = np.flatnonzero(inst.cls == k)
        if pos.size == 0:
            continue
        name = class_names[k] if class_names else f"c{k}"
        parts.append(f"{name}: " + _rle(inst.names[int(y[i])] for i in pos))
    return " | ".join(parts)


def pass_strings(inst: Instance, y) -> list:
    """For a periodic instance: [prefix, pass 1, ..., pass P, suffix] as strings of choice names."""
    per = inst.meta.get("periodic")
    s = "".join(inst.names[int(v)] for v in y)
    if not per:
        return [s]
    a = per["prefix"]; L = per["L"]; P = per["P"]
    return [s[:a]] + [s[a + p * L: a + (p + 1) * L] for p in range(P)] + [s[a + P * L:]]


def is_monotone(inst: Instance, y) -> bool:
    """True iff inside every class m(y_i) is non-decreasing in position and, among equal m,
    a(y_i) is non-increasing (the T3 normal form)."""
    for k in range(inst.K):
        pos = np.flatnonzero(inst.cls == k)
        mv = [inst.m[i, int(y[i])] for i in pos]
        av = [inst.a[i, int(y[i])] for i in pos]
        for j in range(1, len(mv)):
            if mv[j] < mv[j - 1] or (mv[j] == mv[j - 1] and av[j] > av[j - 1]):
                return False
    return True


# =============================================================================================
# Closed form: homogeneous chain, one class, two choices {R, X}, constant budget M
# =============================================================================================
def closed_form_two_choice(N, mR, aR, tR, mX, aX, tX, M) -> dict:
    """Best monotone configuration R^(N-x) X^x of a homogeneous chain (K = 1, constant M_i = M,
    m_X > m_R >= 0, t_R >= t_X).  It is THE optimum under H3 (a_R - m_R >= a_X - m_X).

        X-constraint (x >= 1):  (N - x) m_R + (x - 1) m_X + a_X <= M      (increasing in x)
        R-constraint (x <  N):  (N - x - 1) m_R + a_R        <= M         (decreasing in x)
        x* = clamp( floor((M - a_X - N m_R) / (m_X - m_R)) + 1, 0, N )
        feasible  iff  x* = N  or  (N - x* - 1) m_R + a_R <= M
        V(M) = (N - x*) t_R + x* t_X.
    For m_R = 0:  x* = clamp(floor((M - a_X)/m_X) + 1, 0, N), feasible iff x* = N or a_R <= M.
    Integer / exactly representable data assumed (uses floor of a float quotient)."""
    assert mX > mR >= 0 and tR >= tX
    x = int(math.floor((M - aX - N * mR) / (mX - mR))) + 1
    x = max(0, min(N, x))
    # guard the floor against rounding (exact for integer data)
    while x < N and (N - x - 1) * mR + x * mX + aX <= M:
        x += 1
    while x >= 1 and not ((N - x) * mR + (x - 1) * mX + aX <= M):
        x -= 1
    feas = (x == N) or ((N - x - 1) * mR + aR <= M)
    if not feas:
        return dict(status="infeasible", x=None, cost=INF)
    return dict(status="optimal", x=x, cost=(N - x) * tR + x * tX)


# =============================================================================================
# Cost model and solver selection
# =============================================================================================
# Seconds per elementary operation, measured on this box (benchmarks/g1_remat/RESULTS.md, part c).
# "ops":  brute force -> sum_i C^i partial assignments;   threshold -> configs * N walk steps;
#         table DP    -> C * N * W * EW cell updates;     Pareto DP -> C * (sum of frontier sizes)
#                                                         candidates (2-D state / 3-D state).
TAU = dict(bruteforce=1.3e-8, threshold=2.1e-9, table=1.3e-9, pareto2d=3.4e-8, pareto3d=1.25e-7)
# Per-call / per-stage python overhead in seconds.
TAU_FIXED = dict(bruteforce=2.0e-5, threshold=1.5e-4, table=2.0e-5, pareto=2.0e-5)
TAU_STAGE = dict(bruteforce=6.0e-6, threshold=0.0, table=1.5e-5, pareto=4.0e-5)
SMALL_N_GUARD = 7          # C^N <= 3^7: brute force is the fastest exact solver (measured)
DIRECT_RUN_SECONDS = 2e-3  # an a-priori-costed solver predicted below this is run without a race


def predict_costs(inst: Instance) -> dict:
    """A-priori operation counts / seconds / workspace bytes per applicable solver (nothing is
    run).  Brute force, table DP and threshold enumeration have data-independent operation counts;
    the Pareto entry is an UPPER bound (frontier <= min(C^i, T2(c) count bound, table cells))."""
    N, C = inst.N, inst.C
    H = check_H(inst)
    out = {}
    if N <= 20:
        ops = sum(C ** (i + 1) for i in range(N))
        out["bruteforce"] = dict(ops=ops, bytes=2 * 25 * C ** N,
                                 seconds=TAU["bruteforce"] * ops + TAU_FIXED["bruteforce"] + TAU_STAGE["bruteforce"] * N)
    cells = None
    dims = _table_dims(inst)
    if dims is not None and N:
        W, EW = dims[4], dims[5]
        cells = W * EW
        ops = C * N * cells
        out["table"] = dict(ops=ops, bytes=2 * 8 * cells, W=W, EW=EW, gcd_P=dims[2], gcd_E=dims[3],
                            seconds=TAU["table"] * ops + TAU_FIXED["table"] + TAU_STAGE["table"] * N)
    if H["H1"] and H["H2"] and H["H3"]:
        nconf = threshold_config_count(inst)
        ops = nconf * N
        out["threshold"] = dict(ops=ops, bytes=8 * N * (4 * C + 3), n_configs=nconf,
                                seconds=TAU["threshold"] * ops * (1 if _use_jit() else 200) + TAU_FIXED["threshold"])
    bound = frontier_size_bound(inst)
    fb = [min(b, C ** (i + 1)) for i, b in enumerate(bound)] if H["H1"] else [C ** (i + 1) for i in range(N)]
    if cells is not None:
        fb = [min(b, cells) for b in fb]
    ops = C * sum(fb)
    tau = TAU["pareto3d"] if _e_active(inst) else TAU["pareto2d"]
    out["pareto"] = dict(ops=ops, bytes=(8 * 3 + 13) * C * max(fb) if fb else 0, upper_bound=True,
                         seconds=tau * ops + TAU_FIXED["pareto"] + TAU_STAGE["pareto"] * N,
                         seconds_floor=TAU_FIXED["pareto"] + TAU_STAGE["pareto"] * N)
    return out


def select_solver(inst: Instance) -> dict:
    """Selection rule (benchmarks/g1_remat/RESULTS.md, part c).  Returns
    dict(primary, fallback, budget_seconds, predicted).

    1. Small-N guard: C^N <= 3^SMALL_N_GUARD -> brute force, unconditionally.
    2. Let B be the cheaper of the two solvers whose cost is known a priori and that apply:
       table DP (integer data) and threshold enumeration (H1-H3), with predicted time T_B.
       If none applies -> Pareto DP.
    3. If T_B <= DIRECT_RUN_SECONDS, or T_B is below the Pareto DP's per-stage overhead floor
       -> run B directly.
    4. Otherwise race: run the Pareto DP with time budget T_B and fall back to B if it has not
       finished.  Hence time(auto) = time(Pareto) whenever the Pareto DP is the faster one, and
       <= 2 T_B otherwise: never slower than the Pareto DP baseline by more than
       max(DIRECT_RUN_SECONDS, its own running time), never slower than 2x the a-priori solver."""
    N, C = inst.N, inst.C
    if C ** N <= 3 ** SMALL_N_GUARD:
        return dict(primary="bruteforce", fallback=None, budget_seconds=None, predicted=None)
    pc = predict_costs(inst)
    known = sorted((pc[k]["seconds"], k) for k in ("table", "threshold") if k in pc)
    if not known:
        return dict(primary="pareto", fallback=None, budget_seconds=None, predicted=pc)
    tB, B = known[0]
    if tB <= DIRECT_RUN_SECONDS or tB <= pc["pareto"]["seconds_floor"] or pc["pareto"]["seconds"] <= tB:
        primary = B if not (pc["pareto"]["seconds"] <= tB) else "pareto"
        return dict(primary=primary, fallback=None, budget_seconds=None, predicted=pc)
    return dict(primary="pareto", fallback=B, budget_seconds=tB, predicted=pc)


def _run(inst, method, want_assignment, time_budget=None):
    if method == "bruteforce":
        return solve_bruteforce(inst)
    if method == "threshold":
        return solve_threshold_enum(inst)
    if method == "table":
        return solve_table_dp(inst, want_assignment=want_assignment)
    if method == "pareto":
        return solve_pareto_dp(inst, want_assignment=want_assignment, time_budget=time_budget)
    raise ValueError(method)


def solve(inst: Instance, method: str = "auto", want_assignment: bool = True) -> dict:
    """Dispatch.  method in {'auto', 'bruteforce', 'threshold', 'table', 'pareto'}."""
    if method != "auto":
        res = _run(inst, method, want_assignment)
        res["method"] = method
        return res
    plan = select_solver(inst)
    res = _run(inst, plan["primary"], want_assignment, time_budget=plan["budget_seconds"])
    used = plan["primary"]
    if res["status"] == "aborted":
        res = _run(inst, plan["fallback"], want_assignment)
        used = plan["fallback"] + " (after Pareto race timed out)"
    res["method"] = used
    return res
