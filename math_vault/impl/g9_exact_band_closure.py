"""Exact precision-budgeted rematerialization planning (G9): close the G6 duality gap by a Lagrangian band DP.
    min sum_i t[i,y_i]  s.t.  P_{i-1}(y) + a[i,y_i] <= M[i],  sum_i e[i,y_i] <= E_max       (THM-G1/G6 PC-MCK)
    cost, y, lower_bound, status = plan_exact(m, a, t, e, M, E_max, stats=None)        (notes/coord-4/g9_proofs.md)
1. G6 gives a feasible UB and logged exact dual values phi(p, q) = min q T + p E; take the best mu = p/q.
2. h_i(P) = min suffix sum (q t + p e) at the SAME mu (k-ary checkpoints, never N x W) and n_i(P) = its least E.
3. Exact (P, E) label DP keeping q T + p E + h_i(P) <= Theta = q UB + p E_max (KILL-G9-1: Theta never uses L or a
rounded bound), all E <= E_max (KILL-G9-3); UB tightens online with label + h-optimal suffix (Carlyle, Royset & Wood,
Networks 52, 2008).  One choice byte per kept cell for recovery.  Band size |f + h <= Theta| is measured and reported
('band-full-3d' when >= 50%: KILL-G9-2, the kernel is then the exact 3-D DP); > CELL_CAP cells -> G6 'gap' answer.
Exact for dyadic t, e with sums < 2^52; otherwise the G6 answer stands (G6 runs the exact DP for N <= 64).
"""
import itertools
import math
import os
import sys

import numba
import numpy as np
from numba import njit, prange

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g6_precision_remat_planner as g6  # noqa: E402

CELL_CAP = 1_200_000_000   # kept (i, P, E) cells (1 byte each for recovery + 2 live stage rows of 9 bytes)
BASE_CELLS = 1 << 23       # stage x state cells per base segment of the h recursion (16 bytes each)
FANOUT = 8                 # checkpoint rows per level of the h recursion
FULL_BAND = 0.5            # band / state-space fraction reported as 'band-full-3d' (KILL-G9-2)
INF = math.inf


@njit(cache=True, parallel=True)
def _back(mq, a, M, gP, c1, er, i, h1, n1, h0, n0):
    """h_i from h_{i+1}: min suffix Lagrangian cost from P before stage i; n = least E among its minimisers."""
    W, C = h1.shape[0], mq.shape[1]
    for P in prange(W):
        b, bn = np.inf, 0
        for y in range(C):
            qq = P + mq[i, y]
            if qq < W and P * gP + a[i, y] <= M[i]:
                v = c1[i, y] + h1[qq]
                if v < b:
                    b, bn = v, n1[qq] + er[i, y]
                elif v == b:
                    bn = min(bn, n1[qq] + er[i, y])
        h0[P], n0[P] = b, bn


@njit(cache=True, parallel=True)
def _fwd(mq, a, M, gP, c1, i, f0, f1, h1, theta):
    """f_{i+1} from f_i (min prefix Lagrangian cost); returns (#band states, #states) of stage i+1."""
    W, C = f0.shape[0], mq.shape[1]
    nb, ns = 0, 0
    for qq in prange(W):
        b = np.inf
        for y in range(C):
            P = qq - mq[i, y]
            if P >= 0 and P * gP + a[i, y] <= M[i]:
                b = min(b, f0[P] + c1[i, y])
        f1[qq] = b
        if b < np.inf and h1[qq] < np.inf:
            ns += 1
            nb += 1 if b + h1[qq] <= theta else 0
    return nb, ns


@njit(cache=True)
def _win(mq, er, a, M, gP, i, plo, el, wd, Ei, W):
    """E window [lo, lo + width) of every target P' of stage i + 1 reachable from a non-empty label set."""
    R, C = el.shape[0], mq.shape[1]
    nplo = plo + mq[i].min()
    nR = min(W, plo + R + mq[i].max()) - nplo
    lo = np.full(max(nR, 0), 1 << 62, np.int64); hi = np.full(max(nR, 0), -1, np.int64)
    for k in range(R):
        P = plo + k
        if wd[k] == 0:
            continue
        for y in range(C):
            qq = P + mq[i, y]
            if qq < W and P * gP + a[i, y] <= M[i]:
                lo[qq - nplo] = min(lo[qq - nplo], el[k] + er[i, y])
                hi[qq - nplo] = max(hi[qq - nplo], min(el[k] + wd[k] - 1 + er[i, y], Ei))
    return nplo, lo, np.maximum(hi - lo + 1, 0)


@njit(cache=True, parallel=True)
def _fill(mq, er, a, M, gP, t, i, plo, el, wd, off, T, nplo, nel, nwd, noff, T2, bp, h1, n1, theta, p, q, Ei):
    """Relax every kept label of stage i into stage i + 1 (min T per (P', E'), choice byte); band test with h_{i+1}.
    Returns per-target UB candidates: kept label + an h-optimal suffix of least E (a feasible plan)."""
    nR, C, R = nel.shape[0], mq.shape[1], el.shape[0]
    ub = np.full(nR, np.inf)
    for k2 in prange(nR):
        P2 = nplo + k2; hv = h1[P2]
        if nwd[k2] == 0 or hv == np.inf:
            continue
        for y in range(C):
            k = P2 - mq[i, y] - plo
            if k < 0 or k >= R or wd[k] == 0 or not ((plo + k) * gP + a[i, y] <= M[i]):
                continue
            for j in range(wd[k]):
                E2 = el[k] + j + er[i, y]
                v = T[off[k] + j] + t[i, y]
                if E2 > Ei or v == np.inf or q * v + p * E2 + hv > theta:
                    continue
                d = noff[k2] + E2 - nel[k2]
                if v < T2[d]:
                    T2[d] = v; bp[d] = y
        Ts = (hv - p * n1[P2]) / q          # exact: h - p n = q * (T of that suffix)
        for j in range(nwd[k2]):
            if T2[noff[k2] + j] < np.inf and nel[k2] + j + n1[P2] <= Ei:
                ub[k2] = min(ub[k2], T2[noff[k2] + j] + Ts)
    return ub


@njit(cache=True)
def _trim(nel, nwd, noff, T2, bp):
    """Shrink each window to its finite entries; returns compact (el, wd, off, T, bp)."""
    nR = nel.shape[0]
    el, wd, off = nel.copy(), np.zeros(nR, np.int64), np.zeros(nR, np.int64)
    for k in range(nR):
        a0, a1 = 0, nwd[k] - 1
        while a0 <= a1 and T2[noff[k] + a0] == np.inf:
            a0 += 1
        while a1 >= a0 and T2[noff[k] + a1] == np.inf:
            a1 -= 1
        el[k] += a0; wd[k] = a1 - a0 + 1
        off[k] = off[k - 1] + wd[k - 1] if k else 0
    tot = off[-1] + wd[-1] if nR else 0
    T, b = np.empty(tot), np.empty(tot, np.int8)
    for k in range(nR):
        s = noff[k] + el[k] - nel[k]
        T[off[k]:off[k] + wd[k]] = T2[s:s + wd[k]]; b[off[k]:off[k] + wd[k]] = bp[s:s + wd[k]]
    return el, wd, off, T, b


class _Band:
    def __init__(self, S, a, t, M, c1):
        self.S, self.a, self.t, self.M, self.c1, self.passes = S, a, t, M, c1, 0.0

    def _rows(self, i0, i1, top):
        """Yield (h_i, n_i) for i = i0 .. i1 - 1 ascending from the row at i1: k-ary checkpoints, O(W log N)."""
        S = self.S
        if (i1 - i0) * S.W <= BASE_CELLS or i1 - i0 <= FANOUT:
            out, r = [None] * (i1 - i0), top
            for i in range(i1 - 1, i0 - 1, -1):
                r = self._step(i, r); out[i - i0] = r
            yield from out
            return
        b = np.linspace(i0, i1, FANOUT + 1).astype(np.int64)
        ck, r = {int(i1): top}, top
        for i in range(i1 - 1, int(b[1]) - 1, -1):
            r = self._step(i, r)
            if i in b:
                ck[i] = r
        for j in range(FANOUT):
            yield from self._rows(int(b[j]), int(b[j + 1]), ck.pop(int(b[j + 1])))

    def _step(self, i, r):
        S, h0, n0 = self.S, np.empty(self.S.W), np.empty(self.S.W, np.int64)
        _back(S.mq, self.a, self.M, S.gP, self.c1, S.er, i, r[0], r[1], h0, n0)
        self.passes += 1.0 / S.N
        return h0, n0

    def run(self, p, q, UB, Ei, st):
        """Exact band DP; returns (T*, y) or None if the cell cap is hit."""
        S, N, W = self.S, self.S.N, self.S.W
        top = (np.zeros(W), np.zeros(W, np.int64))
        rows = itertools.chain(self._rows(0, N, top), [top])
        h, theta0 = next(rows)[0], q * UB + p * Ei
        f = np.full(W, np.inf); f[0] = 0.0; f1 = np.empty(W)
        plo, el, wd, off, T = 0, np.zeros(1, np.int64), np.ones(1, np.int64), np.zeros(1, np.int64), np.zeros(1)
        hist, nb, ns, cells, peak_c = [], 1, 1, 1, 1
        for i in range(N):
            h1, n1 = next(rows)
            b_, s_ = _fwd(S.mq, self.a, self.M, S.gP, self.c1, i, f, f1, h1, theta0); f, f1 = f1, f
            nb += b_; ns += s_
            theta = q * UB + p * Ei
            nplo, nel, nwd = _win(S.mq, S.er, self.a, self.M, S.gP, i, plo, el, wd, Ei, W)
            noff = np.concatenate(([0], np.cumsum(nwd)[:-1])).astype(np.int64)
            tot = int(noff[-1] + nwd[-1]) if len(nwd) else 0
            if cells + tot > CELL_CAP:
                st.update(band_states=nb, cells=cells, aborted_at=i)
                return None
            T2, bp = np.full(tot, np.inf), np.zeros(tot, np.int8)
            ub = _fill(S.mq, S.er, self.a, self.M, S.gP, self.t, i, plo, el, wd, off, T, nplo, nel, nwd, noff,
                       T2, bp, h1, n1, theta, p, q, Ei)
            UB = min(UB, float(ub.min(initial=INF)))
            el, wd, off, T, bpc = _trim(nel, nwd, noff, T2, bp)
            nz = np.flatnonzero(wd)
            if len(nz) == 0:  # cannot happen (the optimum survives); defensive
                return None
            s0, s1 = int(nz[0]), int(nz[-1]) + 1
            plo, el, wd, off = nplo + s0, el[s0:s1], wd[s0:s1], off[s0:s1]
            T = T[off[0]:off[-1] + wd[-1]].copy(); bpc = bpc[off[0]:off[-1] + wd[-1]].copy(); off = off - off[0]
            hist.append((plo, el, off, bpc)); cells += len(T); peak_c = max(peak_c, tot)
        k = int(np.argmin(T)); best = float(T[k])
        kk = int(np.searchsorted(off, k, side="right")) - 1
        P, E, y = plo + kk, int(el[kk] + k - off[kk]), np.empty(N, np.int64)
        for i in range(N - 1, -1, -1):              # back-pointer walk: P, E before stage i + 1 -> before stage i
            pl, e_, o_, b_ = hist[i]
            c = int(b_[o_[P - pl] + E - e_[P - pl]]); y[i] = c
            P -= int(S.mq[i, c]); E -= int(S.er[i, c])
        assert P == 0 and E == 0
        st.update(band_states=nb, states=ns, cells=cells, peak_stage_cells=peak_c, UB_final=UB, h_passes=self.passes,
                  band_frac=nb / max(ns, 1), theta0=theta0, workspace_bytes=cells * 1 + 18 * peak_c + 16 * W * 40)
        return best, y


def plan_exact(m, a, t, e, M, E_max, stats=None):
    """(cost, y, lower_bound, status); status 'optimal' = exact; stats gets band diagnostics."""
    old = numba.get_num_threads(); numba.set_num_threads(max(1, min(old, int(os.environ.get("OMP_NUM_THREADS") or 1))))
    try:
        return _plan(m, a, t, e, M, E_max, {} if stats is None else stats)
    finally:
        numba.set_num_threads(old)


def _plan(m, a, t, e, M, E_max, st):
    log, orig = [], g6._Planner.phi

    def logged(self, p, q, full=False):
        r = orig(self, p, q, full); log.append((self, p, q, r)); return r
    g6._Planner.phi = logged
    try:
        cost, y, lb, status = g6.plan_with_precision(m, a, t, e, M, E_max, eps=1.0, stats=st)
    finally:
        g6._Planner.phi = orig
    st.update(g6_status=status, g6_cost=cost, g6_bound=lb)
    if status in ("optimal", "infeasible"):
        return cost, y, lb, status
    m, a, t, e, M = (np.ascontiguousarray(v, dtype=float) for v in (m, a, t, e, M))
    step, gT, S = g6._grid(e), g6._grid(t), (log[0][0] if log else None)
    if status != "gap" or step == 0.0 or gT == 0.0 or S is None:     # inexact data: G6 with its exact fallback
        return g6.plan_with_precision(m, a, t, e, M, E_max, eps=0.0, stats=st)
    Ei = math.floor(float(E_max) / step); Ei -= int(Ei * step > E_max)
    cand = [((r[0] - p * Ei) / q, p, q, r[0]) for s, p, q, r in log if s is S and r is not None and q > 0]
    L, p, q, phi = max(cand)
    big = q * float(t.max() + 1) * S.N + p * float(S.er.max() + 1) * S.N + q * cost + p * Ei
    if big >= 2.0 ** 52 * min(gT, 1.0):
        return g6.plan_with_precision(m, a, t, e, M, E_max, eps=0.0, stats=st)
    B = _Band(S, a, t, M, np.ascontiguousarray(q * t + p * S.e))
    st.update(mu=p / q / step, p=p, q=q, phi=phi, L=L, UB0=cost, Ei=Ei, step=step)
    res = B.run(p, q, cost, Ei, st)
    if res is None:
        st["method"] = "band-capped"
        return cost, y, lb, "gap"
    (best, yb), idx = res, np.arange(S.N)
    st["method"] = "band-full-3d" if st["band_frac"] >= FULL_BAND else "band"
    assert float(e[idx, yb].sum()) <= E_max and abs(float(t[idx, yb].sum()) - best) == 0.0
    st["E"] = float(e[idx, yb].sum()); return best, yb, best, "optimal"
