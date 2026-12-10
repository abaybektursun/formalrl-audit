"""Scalable precision-aware rematerialization planner (G6): PC-MCK with an active precision budget.
    minimise sum_i t[i,y_i]  s.t.  P_{i-1}(y) + a[i,y_i] <= M[i]  (P_i = sum_{j<=i} m[j,y_j]),  sum_i e[i,y_i] <= E_max
    cost, y, lower_bound, status = plan_with_precision(m, a, t, e, M, E_max, eps=0.0)
status: 'optimal' (certified cost == OPT) | 'gap' (lower_bound <= OPT <= cost) | 'infeasible' | 'unknown' (only when
E_max is within rounding of the least achievable E and N > EXACT_N).  y always satisfies the TRUE e and E_max: no side
is relaxed (non-dyadic e is rounded up for the search; the bound pays mu * D for it).  Method (notes/coord-4/
g6_proofs.md): Lagrangian relaxation of E_max; phi(p, q) = min_y sum (q t + p e) under the memory constraints is one
2-D table DP over P (integer m / gcd); max_{mu=p/q} (phi - p E_max)/q by exact Newton line intersection (dyadic data
=> exact sums and ties).  Closure: the DP at mu* also carries, over the cost-tight prefixes of each state, min/max E
and the exact E-set in a 64-wide top window; a backward walk on tight transitions reaches E = E_max (=> cost = bound)
or the largest E <= E_max it can.  Recovery by k-ary checkpointing (no N x W back-pointers); each pass Theta(N W)
time, O(W) space.  Guards: N <= 7 brute force; non-integer m, or a gap left at N <= EXACT_N with eps = 0 -> exact
Pareto DP (impl/g1_prefix_constrained_remat_dp.py).
"""
import math
import os
import sys

import numba
import numpy as np
from numba import njit, prange

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g1_prefix_constrained_remat_dp as g1  # noqa: E402

SMALL_N_GUARD = 7          # brute force (measured fastest exact solver, benchmarks/g1_remat)
EXACT_N = 64               # gap left after closure and N <= EXACT_N -> exact 3-D Pareto DP
BASE_CELLS = 1 << 21       # stage x state cells kept per base segment of the recovery (x 32 bytes)
FANOUT, NCHUNK = 8, 8      # checkpoints per recursion level of the recovery; parallel target chunks per stage
INF, U0, U1 = math.inf, np.uint64(0), np.uint64(1)


@njit(cache=True, inline="always")
def _pmax(Mi, ai, gP, cap):
    """Largest P index with fl(P*gP + ai) <= Mi (clipped to cap), -1 if none."""
    if not (Mi - ai >= 0.0):
        return -1
    p = int(min(math.floor((Mi - ai) / gP), float(cap)))
    while p + 1 <= cap and (p + 1) * gP + ai <= Mi:
        p += 1
    while p >= 0 and not (p * gP + ai <= Mi):
        p -= 1
    return p


@njit(cache=True, parallel=True)
def _sweep(mq, a, M, gP, c1, er, full, i0, i1, f0, n0, x0, r0, lo, hi, sf, sn, sx, sr):
    """Rows before stage i0 -> before stage i1, in place: f = min cost c1 of a feasible prefix ending at P; over its
    cost-tight prefixes n/x = min/max E and (if full) r = their E-set in the top window (bit j <=> E = x - j).
    sf non-empty: row before stage i saved in sf[i-i0] etc.  Returns the reachable window (lo, hi); hi < 0: none."""
    W, C, f, n, x, r = f0.shape[0], mq.shape[1], f0, n0, x0, r0
    g = np.empty(W); gn = np.empty(W, np.int64); gx = np.empty(W, np.int64); gr = np.empty(W, np.uint64)
    pm = np.empty(C, np.int64)
    for i in range(i0, i1):
        if sf.shape[0] > 0:
            sf[i - i0, lo:hi + 1] = f[lo:hi + 1]; sn[i - i0, lo:hi + 1] = n[lo:hi + 1]
            sx[i - i0, lo:hi + 1] = x[lo:hi + 1]; sr[i - i0, lo:hi + 1] = r[lo:hi + 1]
        nlo, nhi = W, -1
        for y in range(C):
            pm[y] = min(_pmax(M[i], a[i, y], gP, W - 1 - mq[i, y]), hi)
            if pm[y] >= lo:
                nlo = min(nlo, lo + mq[i, y]); nhi = max(nhi, pm[y] + mq[i, y])
        if nhi < 0:
            return W, -1
        cs = (nhi - nlo + NCHUNK) // NCHUNK
        for ch in prange(NCHUNK):                       # disjoint target ranges: race-free
            q0 = nlo + ch * cs; q1 = min(nhi + 1, q0 + cs)
            g[q0:q1] = np.inf
            for y in range(C):
                sh = mq[i, y]; u = c1[i, y]; w = er[i, y]
                for q in range(max(q0, lo + sh), min(q1, pm[y] + sh + 1)):
                    p = q - sh
                    v = f[p] + u
                    if v < g[q]:
                        g[q] = v; gn[q] = n[p] + w
                        if full:
                            gx[q] = x[p] + w; gr[q] = r[p]
                    elif v == g[q]:
                        gn[q] = min(gn[q], n[p] + w)
                        if full:                        # merge top windows aligned at max(gx, x + w)
                            d = x[p] + w - gx[q]
                            if d > 0:
                                gr[q] = ((gr[q] << np.uint64(d)) if d < 64 else U0) | r[p]; gx[q] = x[p] + w
                            elif d > -64:
                                gr[q] |= r[p] << np.uint64(-d)
        f, g, n, gn, x, gx, r, gr = g, f, gn, n, gx, x, gr, r
        lo, hi = nlo, nhi
    if (i1 - i0) % 2 == 1:
        f0[lo:hi + 1] = f[lo:hi + 1]; n0[lo:hi + 1] = n[lo:hi + 1]
        x0[lo:hi + 1] = x[lo:hi + 1]; r0[lo:hi + 1] = r[lo:hi + 1]
    return lo, hi


@njit(cache=True)
def _best_target(lo_, hi_, tau, win):
    """Largest E <= tau taken as reachable: exact in the top window [hi_-63, hi_], assumed below it.  -1 if none."""
    j = max(0, hi_ - tau)
    while j < 64 and tau >= lo_:
        if (win >> np.uint64(j)) & U1:
            return hi_ - j
        j += 1
    tt = min(tau, hi_ - 64)
    return tt if tt >= lo_ else -1


@njit(cache=True)
def _trace(mq, a, M, gP, c1, er, i0, i1, sf, sn, sx, sr, q, gq, tau, y):
    """Walk back from state q (cost gq) before stage i1 on cost-tight transitions keeping E <= tau, as close as
    possible.  Returns (q, tau) before stage i0."""
    for i in range(i1 - 1, i0 - 1, -1):
        by, bt = -1, -1
        for c in range(mq.shape[1]):
            p = q - mq[i, c]
            if p < 0 or not (p * gP + a[i, c] <= M[i]) or sf[i - i0, p] + c1[i, c] != gq:
                continue
            tt = _best_target(sn[i - i0, p] + er[i, c], sx[i - i0, p] + er[i, c], tau, sr[i - i0, p])
            bt, by = (tt, c) if tt > bt else (bt, by)
        y[i] = by; q -= mq[i, by]; gq = sf[i - i0, q]; tau = bt - er[i, by]
    return q, tau


class _Planner:
    def __init__(self, mq, gP, a, t, M, er):
        self.mq, self.gP, self.a, self.t, self.M, self.er = mq, gP, a, t, M, er
        self.e, self.N = er.astype(float), len(mq)
        cap = float(np.max(M - a.min(axis=1))) / gP    # the P window: at most M - min a, at most sum of max m
        self.W = int(min(int(mq.max(axis=1).sum()), max(0.0, math.floor(min(cap, 2.0 ** 40))) + mq.max())) + 1
        self.passes, self.peak_bytes = 0.0, 32 * self.W * 9

    def row0(self):
        f = np.full(self.W, np.inf); f[0] = 0.0
        return [f, np.zeros(self.W, np.int64), np.zeros(self.W, np.int64), np.ones(self.W, np.uint64), 0, 0]

    def sweep(self, c1, row, i0, i1, full=True, save=None):
        row = [v.copy() for v in row[:4]] + row[4:]
        z = [np.zeros((0, 0), dt) for dt in (float, np.int64, np.int64, np.uint64)]
        lo, hi = _sweep(self.mq, self.a, self.M, self.gP, c1, self.er, full, i0, i1, *row, *(save or z))
        self.passes += (i1 - i0) / self.N
        return row[:4] + [lo, hi]

    def path(self, c1, row, i0, i1, q, gq, tau, y, nrows=0):
        """k-ary checkpoint recursion: O(FANOUT * depth) rows instead of an N x W back-pointer table."""
        if (L := i1 - i0) * self.W <= BASE_CELLS or L <= FANOUT:
            save = [np.full((L, self.W), np.inf)] + [np.empty((L, self.W), dt)
                                                     for dt in (np.int64, np.int64, np.uint64)]
            self.peak_bytes = max(self.peak_bytes, 32 * self.W * (L + nrows + 3))
            self.sweep(c1, row, i0, i1, True, save)
            return _trace(self.mq, self.a, self.M, self.gP, c1, self.er, i0, i1, *save, q, gq, tau, y)
        b, rows = np.linspace(i0, i1, FANOUT + 1).astype(np.int64), [row]
        for j in range(FANOUT - 1):             # FANOUT - 1 checkpoint rows, then the segments last to first
            rows.append(self.sweep(c1, rows[-1], b[j], b[j + 1]))
        for j in range(FANOUT - 1, -1, -1):
            q, tau = self.path(c1, rows[j], b[j], b[j + 1], q, gq, tau, y, nrows + FANOUT)
            gq = rows[j][0][q]
        return q, tau

    def phi(self, p, q, full=False):
        """Lagrangian value min_y sum (q t + p e) and the min E of its minimisers (one Theta(N W) pass)."""
        c1 = np.ascontiguousarray(q * self.t + p * self.e)
        row = self.sweep(c1, self.row0(), 0, self.N, full)
        f, n, lo, hi = row[0][row[4]:row[5] + 1], row[1][row[4]:row[5] + 1], row[4], row[5]
        return None if hi < 0 else (f.min(), int(n[f == f.min()].min()), c1, row)

    def close(self, res, Emax):
        """Cost-tight path (Lagrangian optimum) with E as large as possible but <= Emax (integer units)."""
        phi, _, c1, (f, n, x, r, lo, hi) = res
        cand = [(_best_target(n[k], x[k], Emax, r[k]), int(k))
                for k in lo + np.flatnonzero((f[lo:hi + 1] == phi) & (n[lo:hi + 1] <= Emax))]
        bt, bq = max(cand) if cand else (-1, -1)
        y = np.full(self.N, -1, np.int64)
        return None if bq < 0 else (self.path(c1, self.row0(), 0, self.N, bq, phi, bt, y), y)[1]


def _grid(v):
    """gcd of v on the 2^-24 grid (0.0 if v is not dyadic there): every sum of entries of v is a multiple of it."""
    w = np.asarray(v, float).reshape(-1) * 2.0 ** 24
    ok = np.all(w == np.rint(w)) and np.max(np.abs(w), initial=0.0) <= 2.0 ** 52
    return float(np.gcd.reduce(np.rint(w).astype(np.int64))) / 2.0 ** 24 if ok else 0.0


def plan_with_precision(m, a, t, e, M, E_max, eps=0.0, stats=None):
    """(cost, y, lower_bound, status); stats (dict) gets diagnostics.  Threads: OMP_NUM_THREADS (the budget)."""
    old = numba.get_num_threads(); numba.set_num_threads(max(1, min(old, int(os.environ.get("OMP_NUM_THREADS") or 1))))
    try:
        return _plan(m, a, t, e, M, E_max, eps, stats)
    finally:
        numba.set_num_threads(old)


def _exact(m, a, t, e, M, E_max, stats):
    cost, y = g1.plan(m, a, t, M, e=e, E_max=E_max)
    stats["method"] = "lagrangian+g1-exact" if "W" in stats else "g1-exact"
    return (cost, y, cost, "optimal") if y is not None else (INF, None, INF, "infeasible")


def _plan(m, a, t, e, M, E_max, eps, stats):
    m, a, t, e, M = (np.ascontiguousarray(v, dtype=float) for v in (m, a, t, e, M))
    N, idx, stats = m.shape[0], np.arange(m.shape[0]), {} if stats is None else stats
    if N == 0:
        return 0.0, np.empty(0, np.int64), 0.0, "optimal"
    mi, E_max = np.rint(m), INF if E_max is None else float(E_max)
    if N <= SMALL_N_GUARD or not np.all(mi == m) or m.min() < 0 or mi.max() > 2.0 ** 40:
        return _exact(m, a, t, e, M, E_max, stats)
    gP = float(np.gcd.reduce(mi.astype(np.int64).reshape(-1))) or 1.0
    step, e_q, D = _grid(e), e, 0.0
    if step == 0.0:                                     # non-dyadic e: round UP onto a 2^-k grid (y stays feasible)
        step = 2.0 ** math.floor(math.log2(max(float(e.max(axis=1).sum()), 1e-300) / 2.0 ** 36))
        e_q = np.ceil(e / step) * step
        D = float((e_q - e).max(axis=1).sum())         # sum_i (e_q - e) <= D: the bound loses mu * D
    step = step if step > 0 else 1.0; er = np.rint(e_q / step).astype(np.int64)
    Ei = min(math.floor(E_max / step), 2 ** 62) if math.isfinite(E_max) else 2 ** 62
    Ei -= int(Ei * step > E_max)
    S = _Planner((mi / gP).astype(np.int64), gP, a, t, M, er)       # E in integer units of `step`
    stats.update(W=S.W, method="lagrangian")
    r0 = S.phi(0.0, 1.0, full=True)
    if r0 is None or Ei < 0:
        return INF, None, INF, "infeasible"
    big = float(np.sum(t.max(axis=1) - t.min(axis=1))) + 1.0         # > any T difference: lexicographic (E, T)
    if r0[1] <= Ei:                                     # budget not binding at mu = 0: exact 2-D optimum
        p, q, (phi, _, c1, row) = 0.0, 1.0, r0
    else:
        rb = S.phi(big, 1.0)
        if rb[1] > Ei:                                  # up-rounded e can hide plans: prove it with e rounded down
            erd = np.floor(e / step).astype(np.int64)
            if D == 0.0 or _Planner(S.mq, gP, a, t, M, erd).phi(big, 1.0)[1] > Ei:
                return INF, None, INF, "infeasible"
            # E_max within rounding of the least achievable E: undecided by the fast path
            return (INF, None, -INF, "unknown") if eps != 0.0 or N > EXACT_N else _exact(m, a, t, e, M, E_max, stats)
        Lt, Le, Rt, Re = r0[0], r0[1], rb[0] - rb[1] * big, rb[1]
        for _ in range(200):                            # Newton / cutting planes on the concave dual
            p, q = Rt - Lt, float(Le - Re)
            phi, En, c1, row = S.phi(p, q, full=True)
            if phi >= q * Lt + p * Le or phi >= q * Rt + p * Re:
                break
            Lt, Le, Rt, Re = ((phi - p * En) / q, En, Rt, Re) if En > Ei else (Lt, Le, (phi - p * En) / q, En)
    gT = _grid(t)                                       # OPT lies on the grid of t (dyadic t)
    exact = D == 0.0 and gT > 0 and N * (q * float(t.max()) + p * float(er.max())) < 2.0 ** 52 * min(gT, 1.0)
    phi_lo = phi if exact else phi * (1.0 - 2.0 * (N + 2) * 2.0 ** -53)    # nonneg sums: |rel. error| <= (N+2)u
    lb = (phi_lo - p * Ei) / q - (p / q) * D / step
    y = S.close((phi, 0, c1, row), Ei)
    y = S.close(S.phi(big, 1.0, full=True), Ei) if y is None else y    # inexact ties (non-dyadic t): min-E plan
    cost = float(np.cumsum(t[idx, y])[-1])               # left-to-right binary64, as the reference evaluates
    stats.update(passes=S.passes, mu=p / q / step, workspace_bytes=S.peak_bytes, E=float(e[idx, y].sum()))
    lb_c = math.ceil(lb / gT - 1e-9 * max(1.0, abs(lb / gT))) * gT if gT > 0 else lb
    if cost <= max(lb_c, lb):
        return cost, y, cost, "optimal"
    return _exact(m, a, t, e, M, E_max, stats) if eps == 0.0 and N <= EXACT_N else (cost, y, lb, "gap")
