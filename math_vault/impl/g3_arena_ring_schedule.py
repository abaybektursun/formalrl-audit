"""Makespan-optimal chunking of a gather -> wire broadcast pipeline under a k-slot arena  --  drop-in (THM-G3).

Model: shards 1..T (sizes s_j) are gathered in order (time alpha_g + beta_g*s_j each) and sent over one FIFO
wire in contiguous chunks (time alpha_w + beta_w*B per chunk of B bytes); no send starts before
theta = t_q + tau (consumer barrier).  A chunk is alive from the start of its gather until its send ends;
at most k chunks and at most M bytes alive (variant "V"), or k fixed slots of M/k bytes (variant "F").

    C, cuts = optimal_schedule(sizes, params, k=2, M=..., variant="V")       # exact DP (claim 2)
    C, cuts = no_arena_schedule(sizes, params, cap=M)                         # O(T) optimiser + lower bound
    t_q     = latest_barrier(sizes, params, k, M, variant, rel_tol=1e-9)      # tolerant t_q* (claims 3, 8)
    C       = makespan(sizes, cuts, params, k, M, variant, t_q)               # recurrence (claim 1)

params = dict(alpha_g=, beta_g=, alpha_w=, beta_w=, tau=).  cuts = sorted interior chunk boundaries in 1..T-1.
Recommended default: k = 2, variant "V" (THM-G3 S1-S3: k = 3 gains <= 0.12% at realistic scale).
"""
from __future__ import annotations

from collections import deque

INF = float("inf")


def _p(params):
    return (float(params["alpha_g"]), float(params["beta_g"]), float(params["alpha_w"]),
            float(params["beta_w"]), float(params.get("tau", 0.0)))


def _chunks(sizes, cuts):
    bnd = [0, *cuts, len(sizes)]
    return ([sum(sizes[bnd[i]:bnd[i + 1]]) for i in range(len(bnd) - 1)],
            [bnd[i + 1] - bnd[i] for i in range(len(bnd) - 1)])


def _co_alive(B_prev, B_new, k, M, variant):
    """d* = number of older chunks that may stay alive while the new one starts (B_prev: most recent last)."""
    if variant == "F":
        return min(k - 1, len(B_prev))
    d, tot = 0, B_new
    while d < min(k - 1, len(B_prev)) and tot + B_prev[-1 - d] <= M:
        tot += B_prev[-1 - d]
        d += 1
    return d


def makespan(sizes, cuts, params, k=2, M=INF, variant="V", t_q=0.0):
    """Earliest-start makespan of a given partition (THM-G3 claim 1); INF if infeasible."""
    ag, bg, aw, bw, tau = _p(params)
    B, n = _chunks(sizes, cuts)
    if variant == "F" and max(B) > M / k:
        return INF
    if max(B) > M:
        return INF
    theta, G, W = t_q + tau, [0.0], [0.0]
    for i in range(len(B)):
        d = _co_alive(B[:i], B[i], k, M, variant)
        G.append(max(G[-1], W[i - d]) + ag * n[i] + bg * B[i])          # W index i-d = W_{l(i)-1}
        W.append(max(G[-1], W[-1], theta) + aw + bw * B[i])
    return W[-1]


def optimal_schedule(sizes, params, k=2, M=INF, variant="V", t_q=0.0):
    """Exact minimum makespan over all partitions (THM-G3 claim 2) -> (C*, cuts).

    State after a chunk ending at e: the last k-1 chunk boundaries and E^(d) = max(G_i, W_{i-d}),
    d = 1..k-1; transitions are isotone in E, so only Pareto-minimal E-vectors are kept.  For k = 2 every
    front has one element: O(T w^2) time with w = max shards per chunk.  Small-T guard: T = 1 is closed-form."""
    ag, bg, aw, bw, tau = _p(params)
    T, theta = len(sizes), t_q + tau
    if k < 2:
        raise ValueError("k >= 2 slots required")
    if T == 0:
        return 0.0, []
    S = [0.0]
    for s in sizes:
        S.append(S[-1] + s)
    cap = M / k if variant == "F" else M
    if T == 1:
        B = S[1]
        return (max(ag + bg * B, theta) + aw + bw * B if B <= cap else INF), []
    # front[(bounds, e)] = list of (E-tuple, parent-key, parent-E) ; bounds = starts of the last <= k-1 chunks
    front = {((), 0): [((0.0,) * (k - 1), None, None)]}
    by_end = {0: [((), 0)]}
    best, best_key = INF, None
    for e in range(T):
        for key in by_end.get(e, []):
            bounds, _ = key
            starts = list(bounds) + [e]
            B_prev = [S[starts[j + 1]] - S[starts[j]] for j in range(len(starts) - 1)]
            for e2 in range(e + 1, T + 1):
                Bn = S[e2] - S[e]
                if Bn > cap:
                    break
                d = _co_alive(B_prev, Bn, k, M, variant)
                gam, om = ag * (e2 - e) + bg * Bn, aw + bw * Bn
                nb = tuple(starts[-(k - 1):]) if k > 1 else ()
                nkey = (nb, e2)
                for E, _, _ in front[key]:
                    if B_prev:
                        W_last = max(E[0], theta) + aw + bw * B_prev[-1]
                        G_new = (E[d - 1] if d >= 1 else W_last) + gam
                        Enew = (max(G_new, W_last),) + tuple(max(G_new, E[j - 1]) for j in range(1, k - 1))
                    else:
                        G_new = gam
                        Enew = (G_new,) * (k - 1)
                    if e2 == T:
                        val = max(Enew[0], theta) + om
                        if val < best:
                            best, best_key = val, (nkey, Enew, key, E)
                        continue
                    lst = front.setdefault(nkey, [])
                    if not lst:
                        by_end.setdefault(e2, []).append(nkey)
                    if any(all(a <= b for a, b in zip(F, Enew)) for F, _, _ in lst):
                        continue
                    lst[:] = [x for x in lst if not all(a <= b for a, b in zip(Enew, x[0]))]
                    lst.append((Enew, key, E))
    if best_key is None:
        return INF, None
    cuts, (key, E) = [], (best_key[2], best_key[3])
    while key is not None and key[1] > 0:                     # walk parents back to the start
        cuts.append(key[1])
        ent = next(x for x in front[key] if x[0] == E)
        key, E = ent[1], ent[2]
    return best, sorted(cuts)


def no_arena_schedule(sizes, params, cap=INF, t_q=0.0):
    """Optimal partition when the arena never blocks (THM-G3 claim 4): O(T) monotone deque.
    With cap = M its value is a lower bound for every k and both variants.  Returns (C, cuts)."""
    ag, bg, aw, bw, tau = _p(params)
    T, theta = len(sizes), t_q + tau
    S = [0.0]
    for s in sizes:
        S.append(S[-1] + s)
    W, H, par = [0.0] * (T + 1), [0.0] * (T + 1), [0] * (T + 1)
    dq, lo, b0 = deque(), 0, 0
    for e in range(1, T + 1):
        while dq and H[dq[-1]] >= H[e - 1]:
            dq.pop()
        dq.append(e - 1)
        c = max(ag * e + bg * S[e], theta)
        while b0 + 1 <= e - 1 and W[b0 + 1] <= c:
            b0 += 1
        while lo < e and S[e] - S[lo] > cap:
            lo += 1
        while dq and dq[0] < max(b0 + 1, lo):
            dq.popleft()
        best, arg = INF, -1
        if lo <= b0 <= e - 1 and W[b0] <= c:
            best, arg = c + aw + bw * (S[e] - S[b0]), b0
        if dq:
            b = dq[0]
            v = max(c, W[b]) + aw + bw * (S[e] - S[b])
            if v < best:
                best, arg = v, b
        W[e], par[e], H[e] = best, arg, best - bw * S[e]
    if W[T] == INF:
        return INF, None
    cuts, e = [], T
    while e > 0:
        e = par[e]
        if e > 0:
            cuts.append(e)
    return W[T], sorted(cuts)


def latest_barrier(sizes, params, k=2, M=INF, variant="V", rel_tol=1e-9, iters=60):
    """Tolerant optimal barrier time max{t_q >= 0 : min_pi C(pi, t_q) <= (1 + rel_tol) C*(0)} by bisection
    (C* is non-decreasing and continuous in t_q).  The exact-tie version is discontinuous in the data
    (THM-G3 claim 8), so a tolerance is part of the specification."""
    C0, _ = optimal_schedule(sizes, params, k, M, variant, 0.0)
    if C0 == INF:
        return None
    target, lo, hi = C0 * (1.0 + rel_tol), 0.0, C0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if optimal_schedule(sizes, params, k, M, variant, mid)[0] <= target:
            lo = mid
        else:
            hi = mid
    return lo
