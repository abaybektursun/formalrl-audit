"""Exact peak-memory-constrained rematerialization planning (recompute / 8-bit store / exact store)  --  drop-in
(THM-G1).

Stage i (chain order) gets a choice y_i in {0: R (recompute), 1: Q (8-bit), 2: X (exact)} with
    m[i,y]  bytes kept from forward to backward,   a[i,y] peak transient bytes while stage i runs (a >= m),
    t[i,y]  recompute time,                         e[i,y] first-order error contribution (THM-G1 claim 6),
and the true peak memory satisfies (timeline lemma, claim 1)  U_i + P_{i-1} + a[i,y_i] <= M_max, i.e.
    P_{i-1}(y) + a[i, y_i] <= M[i] := M_max - U_i,     P_i = sum_{j<=i} m[j, y_j],     sum_i e[i,y_i] <= E_max.

    cost, y = plan(m, a, t, M)                        # minimise sum t subject to the N prefix constraints
    cost, y = plan(m, a, t, M, e=e, E_max=E)          # ... and the additive precision budget
    peak    = peak_bytes(m, a, M, y)                  # max_i P_{i-1} + a[i,y_i] - M[i]  (<= 0 iff feasible)
    y2      = threshold_form(cls, m, a, y)            # R..R Q..Q X..X normal form inside each class (claim 4)

Solver selection (benchmarks/g1_remat/RESULTS.md section (c)): N <= SMALL_N_GUARD -> brute force (fastest
for N <= 7); otherwise the exact Pareto DP (vectorised for the 2-D state (P, cost); staircase skyline for
(P, E, cost)).  Exact for arbitrary real data; returns (inf, None) if infeasible.
"""
from __future__ import annotations

import bisect
from itertools import product

import numpy as np

SMALL_N_GUARD = 7
INF = float("inf")


def peak_bytes(m, a, M, y):
    """max_i (P_{i-1} + a[i, y_i] - M[i]); the plan is memory-feasible iff this is <= 0."""
    m, a, M = np.asarray(m, float), np.asarray(a, float), np.asarray(M, float)
    idx = np.arange(len(y))
    mm, aa = m[idx, y], a[idx, y]
    Pprev = np.concatenate(([0.0], np.cumsum(mm)[:-1]))
    return float(np.max(Pprev + aa - M))


def _bruteforce(m, a, t, M, e, E_max):
    N, C = m.shape
    best, arg = INF, None
    for y in product(range(C), repeat=N):
        y = np.array(y)
        idx = np.arange(N)
        if peak_bytes(m, a, M, y) > 0 or (e is not None and e[idx, y].sum() > E_max):
            continue
        c = float(t[idx, y].sum())
        if c < best:
            best, arg = c, y
    return best, arg


def _pareto_2d(m, a, t, M):
    """Frontier of (P, cost) per stage, vectorised: sort by P, keep strictly decreasing cost."""
    N, C = m.shape
    P, c = np.zeros(1), np.zeros(1)
    hist = []
    for i in range(N):
        cand_P, cand_c, par, ch = [], [], [], []
        for y in range(C):
            ok = P + a[i, y] <= M[i]
            cand_P.append(P[ok] + m[i, y]); cand_c.append(c[ok] + t[i, y])
            par.append(np.flatnonzero(ok)); ch.append(np.full(ok.sum(), y))
        Pn, cn = np.concatenate(cand_P), np.concatenate(cand_c)
        if Pn.size == 0:
            return INF, None
        pn, chn = np.concatenate(par), np.concatenate(ch)
        o = np.lexsort((cn, Pn))                         # P ascending, then cost ascending
        Pn, cn, pn, chn = Pn[o], cn[o], pn[o], chn[o]
        prev_min = np.concatenate(([INF], np.minimum.accumulate(cn)[:-1]))
        keep = cn < prev_min                             # not dominated by a smaller-or-equal P
        P, c = Pn[keep], cn[keep]
        hist.append((pn[keep], chn[keep]))
    j = int(np.argmin(c))
    best, y = float(c[j]), np.empty(N, dtype=np.int64)
    for i in range(N - 1, -1, -1):
        y[i] = hist[i][1][j]
        j = int(hist[i][0][j])
    return best, y


def _pareto_3d(m, a, t, e, M, E_max):
    """Frontier of (P, E, cost): candidates sorted by P; a staircase over (E, cost) answers dominance."""
    N, C = m.shape
    front = [(0.0, 0.0, 0.0, -1, -1)]                   # (P, E, cost, parent, choice)
    hist = []
    for i in range(N):
        cand = [(P + m[i, y], E + e[i, y], c + t[i, y], k, y)
                for k, (P, E, c, _, _) in enumerate(front) for y in range(C)
                if P + a[i, y] <= M[i] and E + e[i, y] <= E_max]
        cand.sort()
        stE, stc, new = [], [], []                       # staircase: E ascending, cost strictly decreasing
        for P, E, c, k, y in cand:
            j = bisect.bisect_right(stE, E)
            if j > 0 and stc[j - 1] <= c:
                continue                                  # dominated (P' <= P, E' <= E, c' <= c)
            hi = j
            while hi < len(stE) and stc[hi] >= c:
                hi += 1
            stE[j:hi], stc[j:hi] = [E], [c]
            new.append((P, E, c, k, y))
        if not new:
            return INF, None
        hist.append(new)
        front = new
    j = min(range(len(front)), key=lambda q: front[q][2])
    best, y = front[j][2], np.empty(N, dtype=np.int64)
    for i in range(N - 1, -1, -1):
        y[i] = hist[i][j][4]
        j = hist[i][j][3]
    return best, y


def plan(m, a, t, M, e=None, E_max=None):
    """Exact optimum of the prefix-constrained multiple-choice knapsack (THM-G1 claim 2).  Arrays m, a, t, e
    have shape (N, C) (C = 3 for R, Q, X); M has shape (N,).  Returns (min total recompute time, y)."""
    m, a, t = (np.asarray(v, dtype=float) for v in (m, a, t))
    M = np.asarray(M, dtype=float)
    N = m.shape[0]
    if N == 0:
        return 0.0, np.empty(0, dtype=np.int64)
    if e is not None:
        e = np.asarray(e, dtype=float)
        if E_max is None or np.isinf(E_max):
            e = None
    if N <= SMALL_N_GUARD:
        return _bruteforce(m, a, t, M, e, E_max)
    if e is None:
        return _pareto_2d(m, a, t, M)
    return _pareto_3d(m, a, t, e, M, float(E_max))


def threshold_form(cls, m, a, y):
    """Within every class, lay the class's multiset of choices out in canonical order (m ascending, ties:
    a descending): R..R Q..Q X..X.  Under THM-G1 (H1)-(H3) the result is feasible with the same cost."""
    cls, y = np.asarray(cls), np.asarray(y).copy()
    m, a = np.asarray(m, float), np.asarray(a, float)
    for k in np.unique(cls):
        pos = np.flatnonzero(cls == k)
        i0 = pos[0]
        key = {c: (m[i0, c], -a[i0, c], c) for c in range(m.shape[1])}
        y[pos] = sorted(y[pos].tolist(), key=lambda c: key[c])
    return y
