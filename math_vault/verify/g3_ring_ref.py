"""
G3 -- k-slot arena ring scheduling for gather -> wire pipelines: exact reference machinery.

Pure Python (stdlib only at import; no side effects).  Definitions follow
notes/coord-4/SPEC.md, section G3, verbatim:

    gamma_i = alpha_g*|I_i| + beta_g*B_i          omega_i = alpha_w + beta_w*B_i
    l(i)    = smallest l <= i with i-l+1 <= k and sum_{m=l..i} B_m <= M      (variant V)
              max(1, i-k+1)   and every B_i <= M/k                          (variant F)
    G_i = max(G_{i-1}, W_{l(i)-1}) + gamma_i
    W_i = max(G_i, W_{i-1}, t_q + tau) + omega_i          G_0 = W_0 = 0,  C_max = W_K

Conventions
-----------
* `sizes`  : sequence of T positive numbers (ints recommended: prefix sums are then exact).
* `cuts`   : sorted interior boundaries p in 1..T-1 ("a chunk ends after shard p", shards 1-based);
             bounds = [0, *cuts, T]; chunk i (1-based) = shards bounds[i-1]+1 .. bounds[i].
* `params` : dict(alpha_g, beta_g, alpha_w, beta_w, tau) or the 5-tuple in that order.
* chunk byte size is ALWAYS computed as the prefix-sum difference S[e]-S[b]; gamma, omega and the two
  recurrences are evaluated with one fixed operation order in evaluate / solve_bruteforce / solve_dp
  (and the C++ kernel in benchmarks/g3_ring), so their makespans agree BIT-FOR-BIT (max is exact,
  every '+' has identical operands).

Barrier decomposition used throughout (proved in benchmarks/g3_ring/RESULTS.md, P3):
for a fixed partition pi and theta = t_q + tau,
        C_max(pi, theta) = max( C0(pi), theta + D(pi) )
where C0 is the no-barrier makespan and D(pi) the longest path from the barrier node to the sink,
obtained from the SAME recurrence started from -inf ("d-recurrence"):
        dG_i = max(dG_{i-1}, dW_{l(i)-1}) + gamma_i,   dW_i = max(dG_i, dW_{i-1}, 0) + omega_i.
Hence, for a partition that is makespan-optimal (value C*), the largest admissible t_q is the
critical-path slack of the barrier node:  t_q*(pi) = C* - tau - D(pi).

The secondary objective needs the exact tie set of the primary one; binary64 breaks mathematically
equal makespans by ulps, so solve_bruteforce / solve_dp / t_q_star take `tol` (relative; 0 = bitwise).
Use dyadic or integer data (exact in binary64) or tol ~ 1e-12.

Exact optimisation (solve_dp): reduced state.  With E^(d)_i := max(G_i, W_{i-d}), d = 1..k-1,
        W_i       = max(E^(1)_i, theta) + omega_i
        G_{i+1}   = (W_i if d*=0 else E^(d*)_i) + gamma_{i+1},  d* = i+1-l(i+1) = #older chunks co-alive
        E^(1)_{i+1} = max(G_{i+1}, W_i),     E^(d)_{i+1} = max(G_{i+1}, E^(d-1)_i)   (d >= 2)
so the continuous state has k-1 coordinates (ONE scalar for k = 2), every map is isotone, and
Pareto pruning of (E^(1..k-1)) per discrete state (last k-1 chunk boundaries) is exact.
"""
from __future__ import annotations

import heapq
from collections import deque

INF = float("inf")
NEG = float("-inf")

__all__ = [
    "evaluate", "simulate_events", "solve_bruteforce", "solve_dp", "t_q_star", "subgradient",
    "gathered_fraction", "flowshop_formula", "solve_flowshop", "greedy_cuts", "singleton_cuts",
    "l_index", "is_unimodal",
]


# ----------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------
def _P(params):
    if isinstance(params, dict):
        return (float(params["alpha_g"]), float(params["beta_g"]), float(params["alpha_w"]),
                float(params["beta_w"]), float(params.get("tau", 0.0)))
    ag, bg, aw, bw, tau = params
    return float(ag), float(bg), float(aw), float(bw), float(tau)


def _prefix(sizes):
    S = [0]
    acc = 0
    for s in sizes:
        acc = acc + s
        S.append(acc)
    return S


def _bounds(cuts, T):
    bnd = [0]
    for c in cuts:
        c = int(c)
        if not (bnd[-1] < c < T):
            raise ValueError("cuts must be strictly increasing interior positions in 1..T-1")
        bnd.append(c)
    bnd.append(T)
    return bnd


def _cap_ok(B, k, M, isF):
    return (B * k <= M) if isF else (B <= M)


def singleton_cuts(T):
    """One shard per chunk."""
    return list(range(1, T))


def greedy_cuts(sizes, target):
    """Baseline 'fixed chunk = target': fill consecutive shards while the chunk stays <= target
    (a shard larger than target forms a chunk of its own)."""
    cuts, acc = [], 0
    for j, s in enumerate(sizes):
        if acc > 0 and acc + s > target:
            cuts.append(j)
            acc = 0
        acc += s
    return cuts


def is_unimodal(seq):
    """non-decreasing then non-increasing"""
    i, n = 0, len(seq)
    while i + 1 < n and seq[i] <= seq[i + 1]:
        i += 1
    while i + 1 < n and seq[i] >= seq[i + 1]:
        i += 1
    return i == n - 1


def l_index(sizes, cuts, k, M, variant="V"):
    """l(i) for i = 1..K exactly as in the spec (returned as a list indexed by i-1)."""
    T = len(sizes)
    S = _prefix(sizes)
    bnd = _bounds(cuts, T)
    K = len(bnd) - 1
    out = []
    for i in range(1, K + 1):
        lmin = max(1, i - k + 1)
        if variant == "F":
            out.append(lmin)
            continue
        l = i
        while l > lmin and S[bnd[i]] - S[bnd[l - 2]] <= M:
            l -= 1
        out.append(l)
    return out


# ----------------------------------------------------------------------------------------------
# 1. evaluate: the spec recurrence
# ----------------------------------------------------------------------------------------------
def evaluate(sizes, cuts, params, k, M, variant="V", t_q=0.0):
    """Earliest-start schedule of a fixed partition via the spec recurrence.

    Returns a dict: feasible, K, bounds, B, n, gamma, omega, l, gather_start, G, wire_start, W
    (all lists indexed by chunk-1), C_max, downtime (= C_max - t_q), critical_path (list of
    (machine, chunk) with machine in {'G','W'}, chunk 1-based, in time order), critical_source
    ('origin' = time 0, or 'barrier' = t_q + tau), C0 (no-barrier makespan), D (barrier tail:
    longest path from the barrier node to the sink), tq_max (= C_max - tau - D: the largest t_q'
    with C_max(t_q') <= C_max, i.e. the barrier slack).
    Tie-breaking on the critical path: at a W node prefer G_i, then W_{i-1}, then the barrier;
    at a G node prefer G_{i-1} over W_{l(i)-1}.
    """
    ag, bg, aw, bw, tau = _P(params)
    isF = variant == "F"
    if variant not in ("V", "F"):
        raise ValueError("variant must be 'V' or 'F'")
    T = len(sizes)
    S = _prefix(sizes)
    bnd = _bounds(cuts, T)
    K = len(bnd) - 1
    theta = t_q + tau
    B = [S[bnd[i + 1]] - S[bnd[i]] for i in range(K)]
    n = [bnd[i + 1] - bnd[i] for i in range(K)]
    res = {"feasible": True, "K": K, "bounds": bnd, "B": B, "n": n}
    if any(not _cap_ok(b, k, M, isF) for b in B):
        res.update(feasible=False, C_max=INF, downtime=INF, critical_path=[], critical_source=None,
                   G=[], W=[], gather_start=[], wire_start=[], l=[], gamma=[], omega=[],
                   C0=INF, D=INF, tq_max=NEG)
        return res
    G = [0.0] * (K + 1)
    W = [0.0] * (K + 1)
    aW = [0.0] * (K + 1)        # no-barrier wire completions (C0)
    aG = [0.0] * (K + 1)
    dG = [NEG] * (K + 1)        # barrier-to-node longest paths
    dW = [NEG] * (K + 1)
    L = [0] * (K + 1)
    gam = [0.0] * (K + 1)
    om = [0.0] * (K + 1)
    gs = [0.0] * (K + 1)
    ws = [0.0] * (K + 1)
    for i in range(1, K + 1):
        Bi = B[i - 1]
        lmin = max(1, i - k + 1)
        if isF:
            l = lmin
        else:
            l = i
            while l > lmin and S[bnd[i]] - S[bnd[l - 2]] <= M:
                l -= 1
        L[i] = l
        g_ = ag * n[i - 1] + bg * Bi
        o_ = aw + bw * Bi
        gam[i], om[i] = g_, o_
        gs[i] = max(G[i - 1], W[l - 1])
        G[i] = gs[i] + g_
        ws[i] = max(max(G[i], W[i - 1]), theta)
        W[i] = ws[i] + o_
        aG[i] = max(aG[i - 1], aW[l - 1]) + g_
        aW[i] = max(aG[i], aW[i - 1]) + o_
        dG[i] = max(dG[i - 1], dW[l - 1]) + g_
        dW[i] = max(max(dG[i], dW[i - 1]), 0.0) + o_
    # critical path by backtracking
    path = []
    node = ("W", K)
    source = "origin"
    while True:
        path.append(node)
        m, i = node
        if m == "W":
            if G[i] >= W[i - 1] and G[i] >= theta:
                node = ("G", i)
            elif W[i - 1] >= theta and i > 1:
                node = ("W", i - 1)
            elif W[i - 1] >= theta:          # i == 1 and W_0 = 0 >= theta, G_1 < 0 impossible
                source = "origin"
                break
            else:
                source = "barrier"
                break
        else:
            if i == 1:
                source = "origin"
                break
            l = L[i]
            if G[i - 1] >= W[l - 1] or l == 1:
                node = ("G", i - 1)
            else:
                node = ("W", l - 1)
    path.reverse()
    C = W[K]
    res.update(C_max=C, downtime=C - t_q, critical_path=path, critical_source=source,
               G=G[1:], W=W[1:], gather_start=gs[1:], wire_start=ws[1:], l=L[1:],
               gamma=gam[1:], omega=om[1:], C0=aW[K], D=dW[K], tq_max=(C - tau) - dW[K])
    return res


def gathered_fraction(sizes, cuts, params, k, M, variant="V", t_q=0.0, t=None):
    """Fraction of S_tot gathered by time t (default t = t_q) in the earliest-start schedule run with
    barrier t_q.  Returns (phi_frac, phi_shard): phi_shard counts completed shards only; phi_frac adds
    the linear partial progress of the in-flight shard (alpha_g is paid up-front, then 1/beta_g bytes/s).
    """
    ag, bg, aw, bw, tau = _P(params)
    if t is None:
        t = t_q
    ev = evaluate(sizes, cuts, params, k, M, variant, t_q)
    if not ev["feasible"]:
        return (float("nan"), float("nan"))
    bnd = ev["bounds"]
    done = 0.0
    part = 0.0
    for i in range(ev["K"]):
        cur = ev["gather_start"][i]
        if cur >= t:
            break
        for j in range(bnd[i], bnd[i + 1]):
            s = sizes[j]
            end = cur + (ag + bg * s)
            if end <= t:
                done += s
            else:
                if bg > 0:
                    part = min(float(s), max(0.0, (t - cur - ag) / bg))
                break
            cur = end
        else:
            continue
        break
    tot = float(sum(sizes))
    return ((done + part) / tot, done / tot)


# ----------------------------------------------------------------------------------------------
# 2. independent discrete-event simulator of the physical system
# ----------------------------------------------------------------------------------------------
def simulate_events(sizes, cuts, params, k, M, variant="V", t_q=0.0,
                    gather_delays=None, wire_delays=None, wire_policy="fifo"):
    """Discrete-event simulation of the physical pipeline.  Does NOT use l(i) or the closed recurrence.

    Physical rules
      * one gatherer, shards in fixed order, shard j takes alpha_g + beta_g*s_j, non-preemptive;
      * a chunk is admitted (its full byte size reserved) at the instant its first shard starts; admission
        requires  #alive + 1 <= k  and  (V) alive_bytes + B <= M   /  (F) B <= M/k (a free slot);
      * a chunk stays alive until its wire send completes; memory freed at time t is usable at time t;
      * one wire, a send takes alpha_w + beta_w*B, may not start before t_q + tau, serves gathered chunks
        in `wire_policy` order ('fifo' = the spec; 'lifo' / 'largest' / 'smallest' are OUT-OF-SPEC probes).
    Inserted idle
      * gather_delays: length T (per shard) or length K (per chunk, applied to its first shard):
        extra idle inserted AFTER the gatherer has become eligible to start that shard;
      * wire_delays: length K: extra idle inserted after the wire has become eligible to start that chunk.
        With all delays zero this is the earliest-start (non-delay) schedule.
    Returns dict(feasible, G, W, gather_start, wire_start, C_max, peak_alive, peak_bytes, wire_order).
    Times are accumulated shard by shard, so they agree with `evaluate` only up to rounding
    (exactly when all data are dyadic rationals).
    """
    ag, bg, aw, bw, tau = _P(params)
    isF = variant == "F"
    T = len(sizes)
    bnd = _bounds(cuts, T)
    K = len(bnd) - 1
    Bc = [sum(sizes[bnd[i]:bnd[i + 1]]) for i in range(K)]
    if any(not _cap_ok(b, k, M, isF) for b in Bc):
        return {"feasible": False, "C_max": INF}
    chunk_of = [0] * T
    first = [False] * T
    last = [False] * T
    for i in range(K):
        for j in range(bnd[i], bnd[i + 1]):
            chunk_of[j] = i
        first[bnd[i]] = True
        last[bnd[i + 1] - 1] = True
    gd = [0.0] * T
    if gather_delays is not None:
        if len(gather_delays) == T:
            gd = [float(x) for x in gather_delays]
        elif len(gather_delays) == K:
            for i in range(K):
                gd[bnd[i]] = float(gather_delays[i])
        else:
            raise ValueError("gather_delays must have length T or K")
    wd = [0.0] * K if wire_delays is None else [float(x) for x in wire_delays]
    if any(x < 0 for x in gd) or any(x < 0 for x in wd):
        raise ValueError("delays must be non-negative")
    barrier = t_q + tau

    heap = []
    seq = [0]

    def push(t, prio, kind, payload):
        seq[0] += 1
        heapq.heappush(heap, (t, prio, seq[0], kind, payload))

    alive = {}                      # chunk -> reserved bytes
    ready = []                      # gathered chunks waiting for the wire
    st = {"g": "idle", "w": "idle", "next": 0, "open": barrier <= 0.0,
          "peak_alive": 0, "peak_bytes": 0}
    Gt = [None] * K
    Wt = [None] * K
    Gs = [None] * K
    Ws = [None] * K
    order = []

    def admissible(c):
        if len(alive) + 1 > k:
            return False
        if isF:
            return True             # slot size already checked
        return sum(alive.values()) + Bc[c] <= M

    def start_shard(now, j):
        c = chunk_of[j]
        if first[j]:
            assert admissible(c), "arena admission violated"
            alive[c] = Bc[c]
            Gs[c] = now
            st["peak_alive"] = max(st["peak_alive"], len(alive))
            st["peak_bytes"] = max(st["peak_bytes"], sum(alive.values()))
        st["g"] = "busy"
        push(now + (ag + bg * sizes[j]), 0, "gdone", j)

    def try_gather(now):
        if st["g"] != "idle" or st["next"] >= T:
            return
        j = st["next"]
        if first[j] and not admissible(chunk_of[j]):
            return
        if gd[j] > 0.0:
            st["g"] = "armed"
            push(now + gd[j], 1, "gtry", j)
        else:
            start_shard(now, j)

    def start_wire(now, c):
        ready.remove(c)
        st["w"] = "busy"
        Ws[c] = now
        order.append(c + 1)
        push(now + (aw + bw * Bc[c]), 0, "wdone", c)

    def try_wire(now):
        if st["w"] != "idle" or not ready or not st["open"]:
            return
        if wire_policy == "fifo":
            c = ready[0]
        elif wire_policy == "lifo":
            c = ready[-1]
        elif wire_policy == "largest":
            c = max(ready, key=lambda x: (Bc[x], -x))
        elif wire_policy == "smallest":
            c = min(ready, key=lambda x: (Bc[x], x))
        else:
            raise ValueError("unknown wire_policy")
        if wd[c] > 0.0:
            st["w"] = "armed"
            push(now + wd[c], 1, "wtry", c)
        else:
            start_wire(now, c)

    if not st["open"]:
        push(barrier, 0, "bopen", None)
    try_gather(0.0)
    now = 0.0
    while heap:
        now, _, _, kind, x = heapq.heappop(heap)
        if kind == "gdone":
            st["g"] = "idle"
            st["next"] = x + 1
            if last[x]:
                c = chunk_of[x]
                Gt[c] = now
                ready.append(c)
                try_wire(now)
            try_gather(now)
        elif kind == "wdone":
            st["w"] = "idle"
            del alive[x]
            Wt[x] = now
            try_wire(now)
            try_gather(now)
        elif kind == "bopen":
            st["open"] = True
            try_wire(now)
        elif kind == "gtry":
            start_shard(now, x)
        elif kind == "wtry":
            start_wire(now, x)
    done = all(w is not None for w in Wt)
    return {"feasible": True, "completed": done, "G": Gt, "W": Wt, "gather_start": Gs, "wire_start": Ws,
            "C_max": (max(Wt) if done else INF), "peak_alive": st["peak_alive"],
            "peak_bytes": st["peak_bytes"], "wire_order": order}


# ----------------------------------------------------------------------------------------------
# 3. brute force over all 2^(T-1) partitions
# ----------------------------------------------------------------------------------------------
def solve_bruteforce(sizes, params, k, M, variant="V", t_q=0.0, keep=32, naive=False, max_T=22,
                     with_phi=True, tol=0.0):
    """Exhaustive optimum over all 2^(T-1) contiguous partitions (no pruning).

    Primary: minimise C_max at barrier t_q (default 0).  Secondary: among partitions with
    C_max <= C* (1 + tol) (tol = 0: bitwise ties), minimise the barrier tail D, i.e. maximise t_q*.
    NOTE: the secondary objective depends on the exact TIE SET of the primary one.  Makespans that are
    equal in exact arithmetic can differ by ulps in binary64 (different association of the same sum), so
    with non-dyadic data use tol ~ 1e-12, or use dyadic/integer data for which binary64 is exact.
    Returns dict: C_max, n_partitions, n_feasible, n_optimal, n_lex_optimal, D_min,
      t_q_star (= max(0, (C* - t_q - tau) - D_min) measured from the given t_q, so with t_q=0 it is the
      spec's t_q*), cuts (canonical lexicographic optimum: min D, then fewest chunks, then smallest cuts),
      optimal_partitions (up to `keep`, canonical order, as (cuts, D)), phi_star (phi_frac of `cuts`),
      phi_range (min/max phi_frac over all lex-optimal partitions; only if n_lex_optimal <= keep*8).
      with_phi=False skips the two phi fields (faster).
    naive=True enumerates bitmasks and calls evaluate() on each partition (slow; cross-check only).
    """
    ag, bg, aw, bw, tau = _P(params)
    isF = variant == "F"
    T = len(sizes)
    if T > max_T:
        raise ValueError("brute force limited to T <= %d" % max_T)
    S = _prefix(sizes)
    theta = t_q + tau
    best = [INF]
    opt = []
    counts = [0, 0]             # partitions seen (leaves), feasible leaves

    if naive:
        for mask in range(1 << (T - 1)):
            cuts = [p for p in range(1, T) if (mask >> (p - 1)) & 1]
            ev = evaluate(sizes, cuts, params, k, M, variant, t_q)
            counts[0] += 1
            if not ev["feasible"]:
                continue
            counts[1] += 1
            C = ev["C_max"]
            if C < best[0]:
                best[0] = C
                thr = C * (1.0 + tol)
                opt[:] = [o for o in opt if o[3] <= thr]
            if C <= best[0] * (1.0 + tol):
                opt.append((ev["D"], ev["K"], tuple(cuts), C))
    else:
        bnd = [0]
        G = [0.0]
        W = [0.0]
        dG = [NEG]
        dW = [NEG]

        def rec(b):
            i = len(bnd)
            Gp = G[i - 1]
            Wp = W[i - 1]
            dGp = dG[i - 1]
            dWp = dW[i - 1]
            lmin = i - k + 1 if i - k + 1 > 1 else 1
            for e in range(b + 1, T + 1):
                Bc = S[e] - S[b]
                if not ((Bc * k <= M) if isF else (Bc <= M)):
                    break
                if isF:
                    l = lmin
                else:
                    l = i
                    while l > lmin and S[e] - S[bnd[l - 2]] <= M:
                        l -= 1
                gam = ag * (e - b) + bg * Bc
                om = aw + bw * Bc
                x = W[l - 1]
                g = (Gp if Gp >= x else x) + gam
                w = g if g >= Wp else Wp
                if theta > w:
                    w = theta
                w = w + om
                x = dW[l - 1]
                dg = (dGp if dGp >= x else x) + gam
                dw = dg if dg >= dWp else dWp
                if 0.0 > dw:
                    dw = 0.0
                dw = dw + om
                if e == T:
                    counts[1] += 1
                    if w < best[0]:
                        best[0] = w
                        thr = w * (1.0 + tol)
                        opt[:] = [o for o in opt if o[3] <= thr]
                    if w <= best[0] * (1.0 + tol):
                        opt.append((dw, i, tuple(bnd[1:]), w))
                else:
                    bnd.append(e)
                    G.append(g)
                    W.append(w)
                    dG.append(dg)
                    dW.append(dw)
                    rec(e)
                    bnd.pop()
                    G.pop()
                    W.pop()
                    dG.pop()
                    dW.pop()

        rec(0)
        counts[0] = 1 << (T - 1)

    out = {"C_max": best[0], "n_partitions": counts[0], "n_feasible": counts[1],
           "n_optimal": len(opt), "feasible": bool(opt)}
    if not opt:
        out.update(cuts=None, D_min=INF, t_q_star=float("nan"), phi_star=float("nan"),
                   n_lex_optimal=0, optimal_partitions=[])
        return out
    opt.sort()
    Dmin = opt[0][0]
    lex = [o for o in opt if o[0] == Dmin]
    tqs = max(0.0, (best[0] - theta) - Dmin)
    cuts = list(opt[0][2])
    out.update(cuts=cuts, D_min=Dmin, t_q_star=tqs, n_lex_optimal=len(lex),
               optimal_partitions=[(list(o[2]), o[0]) for o in opt[:keep]])
    if not with_phi:
        return out
    out["phi_star"] = gathered_fraction(sizes, cuts, params, k, M, variant, t_q + tqs)[0]
    if len(lex) <= min(keep * 8, 4096):
        ph = [gathered_fraction(sizes, list(o[2]), params, k, M, variant, t_q + tqs)[0] for o in lex]
        out["phi_range"] = (min(ph), max(ph))
    return out


# ----------------------------------------------------------------------------------------------
# 4. exact Pareto DP (generic k >= 1, both variants)
# ----------------------------------------------------------------------------------------------
def _dominates(u, v):
    for a, c in zip(u, v):
        if a > c:
            return False
    return True


def solve_dp(sizes, params, k, M, variant="V", t_q=0.0, lex=True, tol=0.0):
    """Exact optimisation over partitions by Pareto dynamic programming.

    Discrete state  : (c_{i-k+1}, ..., c_{i-1}; e) = start boundaries of the last k-1 chunks and the
                      end e of chunk i (variant F: only (c_{i-1}; e), because l(i) ignores sizes).
    Continuous state: E^(d) = max(G_i, W_{i-d}), d = 1..max(k-1,1)   [k = 2: ONE scalar]
                      (+ the same coordinates of the d-recurrence when lex=True, to minimise the
                      barrier tail D among makespan-optimal partitions, i.e. to maximise t_q).
    All transition maps are isotone in every coordinate, so component-wise dominance pruning is exact.
    tol: the secondary objective is taken over partitions with C_max <= C*(1+tol) (see the NOTE in
    solve_bruteforce); exact for every tol >= 0 because the Pareto front in (E, dE) is kept in full.
    Returns dict: C_max, cuts, D_min, t_q_star, phi_star (lex=True), stats{states, transitions,
    tuples, max_front, mean_front, dim}.
    Complexity: k=2 without lex: front size is exactly 1  =>  O(T w^2) time, O(T w) space, w = max
    number of shards of a chunk (w <= T).  Otherwise O(#states * w * F * dim) with F the measured
    frontier size.
    """
    ag, bg, aw, bw, tau = _P(params)
    isF = variant == "F"
    if k < 1:
        raise ValueError("k >= 1 required")
    T = len(sizes)
    S = _prefix(sizes)
    theta = t_q + tau
    Dm = max(k - 1, 1)
    klen = 1 if isF else Dm              # number of start boundaries kept in the key
    # layers[e]: dict key -> list of entries (vals, parent_entry, b)
    layers = [dict() for _ in range(T + 1)]
    n_trans = 0

    def insert(front, vals, parent, b):
        for ent in front:
            if _dominates(ent[0], vals):
                return
        keepers = [ent for ent in front if not _dominates(vals, ent[0])]
        keepers.append((vals, parent, b))
        front[:] = keepers

    # first chunk (0, e]
    for e in range(1, T + 1):
        Bc = S[e] - S[0]
        if not _cap_ok(Bc, k, M, isF):
            break
        g = 0.0 + (ag * e + bg * Bc)
        vals = (g,) * Dm + ((NEG,) * Dm if lex else ())
        key = (0,) * klen
        layers[e].setdefault(key, []).append((vals, None, 0))
        n_trans += 1

    for e in range(1, T):
        for key, front in layers[e].items():
            b = key[-1]
            om = aw + bw * (S[e] - S[b])
            for ent in front:
                v = ent[0]
                w = (v[0] if v[0] >= theta else theta) + om
                if lex:
                    dw = (v[Dm] if v[Dm] >= 0.0 else 0.0) + om
                for e2 in range(e + 1, T + 1):
                    Bc = S[e2] - S[e]
                    if not _cap_ok(Bc, k, M, isF):
                        break
                    # depth d* = number of older chunks co-alive with the new chunk at its start
                    if k == 1:
                        d = 0
                    elif isF:
                        d = k - 1
                    else:
                        d = 0
                        for dd in range(k - 1, 0, -1):
                            if S[e2] - S[key[-dd]] <= M:
                                d = dd
                                break
                    gam = ag * (e2 - e) + bg * Bc
                    g = (w if d == 0 else v[d - 1]) + gam
                    nv = [g if g >= w else w]
                    for q in range(1, Dm):
                        x = v[q - 1]
                        nv.append(g if g >= x else x)
                    if lex:
                        dg = (dw if d == 0 else v[Dm + d - 1]) + gam
                        nv.append(dg if dg >= dw else dw)
                        for q in range(1, Dm):
                            x = v[Dm + q - 1]
                            nv.append(dg if dg >= x else x)
                    nkey = (e,) if isF else (key[1:] + (e,))
                    insert(layers[e2].setdefault(nkey, []), tuple(nv), ent, e)
                    n_trans += 1

    finals = []
    for key, front in layers[T].items():
        b = key[-1]
        om = aw + bw * (S[T] - S[b])
        for ent in front:
            v = ent[0]
            C = (v[0] if v[0] >= theta else theta) + om
            D = ((v[Dm] if v[Dm] >= 0.0 else 0.0) + om) if lex else 0.0
            finals.append((C, D, ent))
    bestC = min((f[0] for f in finals), default=INF)
    bestD, selC, best_ent = INF, INF, None
    thr = bestC * (1.0 + tol)
    for C, D, ent in finals:
        if C <= thr and (D < bestD or (D == bestD and C < selC)):
            bestD, selC, best_ent = D, C, ent
    n_states = sum(len(L) for L in layers)
    fronts = [len(f) for L in layers for f in L.values()]
    stats = {"states": n_states, "transitions": n_trans, "tuples": sum(fronts),
             "max_front": max(fronts) if fronts else 0,
             "mean_front": (sum(fronts) / len(fronts)) if fronts else 0.0,
             "dim": Dm * (2 if lex else 1)}
    out = {"C_max": bestC, "feasible": best_ent is not None, "stats": stats}
    if best_ent is None:
        out.update(cuts=None, D_min=INF, t_q_star=float("nan"), phi_star=float("nan"))
        return out
    cuts = []
    ent = best_ent
    while ent is not None:
        if ent[2] > 0:
            cuts.append(ent[2])
        ent = ent[1]
    cuts.reverse()
    out["cuts"] = cuts
    if lex:
        tqs = max(0.0, (bestC - theta) - bestD)
        out.update(D_min=bestD, t_q_star=tqs,
                   phi_star=gathered_fraction(sizes, cuts, params, k, M, variant, t_q + tqs)[0])
    return out


# ----------------------------------------------------------------------------------------------
# 5. t_q*: barrier slack
# ----------------------------------------------------------------------------------------------
def t_q_star(sizes, params, k, M, variant="V", cuts=None, C_target=None, method="dp", tol=0.0):
    """Largest t_q that keeps the makespan at its optimum.

    cuts given : slack of the barrier node for that fixed partition,
                 t_q*(pi) = C_target - tau - D(pi), C_target defaulting to C_max(pi; t_q=0);
                 returns -inf if C0(pi) > C_target (the partition cannot reach the target at all).
    cuts None  : maximised over all makespan-optimal partitions: C* - tau - min{D(pi): C_max(pi)=C*},
                 by the lexicographic Pareto DP (method='dp') or exhaustively (method='bruteforce');
                 tol relaxes the tie set to C_max(pi) <= C*(1+tol) (needed for non-dyadic float data).
    """
    ag, bg, aw, bw, tau = _P(params)
    if cuts is not None:
        ev = evaluate(sizes, cuts, params, k, M, variant, 0.0)
        if not ev["feasible"]:
            return float("nan")
        C = ev["C_max"] if C_target is None else C_target
        if ev["C0"] > C:
            return NEG
        return (C - tau) - ev["D"]
    if method == "dp":
        return solve_dp(sizes, params, k, M, variant, lex=True, tol=tol)["t_q_star"]
    return solve_bruteforce(sizes, params, k, M, variant, tol=tol, with_phi=False)["t_q_star"]


# ----------------------------------------------------------------------------------------------
# 6. subgradient from the critical path (R5)
# ----------------------------------------------------------------------------------------------
def subgradient(sizes, cuts, params, k, M, variant="V", t_q=0.0):
    """Partial derivatives of C_max of a FIXED partition read off the critical path:
        C_max = [t_q + tau if source == barrier] + sum_{G nodes} gamma_i + sum_{W nodes} omega_i
    Returns dict(alpha_g, beta_g, alpha_w, beta_w, tau, t_q, sizes=[dC/ds_j], C_max, critical_path,
    critical_source).  It is the gradient wherever the critical path is unique and (variant V) no
    arena test sum_{m=l..i} B_m <= M is tight; otherwise it is one element of the subdifferential of
    the max-plus form with l(.) frozen.
    """
    ag, bg, aw, bw, tau = _P(params)
    ev = evaluate(sizes, cuts, params, k, M, variant, t_q)
    if not ev["feasible"]:
        raise ValueError("infeasible partition")
    bnd = ev["bounds"]
    d = {"alpha_g": 0.0, "beta_g": 0.0, "alpha_w": 0.0, "beta_w": 0.0}
    ds = [0.0] * len(sizes)
    for m, i in ev["critical_path"]:
        if m == "G":
            d["alpha_g"] += ev["n"][i - 1]
            d["beta_g"] += ev["B"][i - 1]
            for j in range(bnd[i - 1], bnd[i]):
                ds[j] += bg
        else:
            d["alpha_w"] += 1.0
            d["beta_w"] += ev["B"][i - 1]
            for j in range(bnd[i - 1], bnd[i]):
                ds[j] += bw
    barrier = 1.0 if ev["critical_source"] == "barrier" else 0.0
    d.update(tau=barrier, t_q=barrier, sizes=ds, C_max=ev["C_max"],
             critical_path=ev["critical_path"], critical_source=ev["critical_source"])
    return d


# ----------------------------------------------------------------------------------------------
# 7. no-arena (k = infinity) two-machine flow shop: closed form and O(T) exact partition optimiser
# ----------------------------------------------------------------------------------------------
def flowshop_formula(sizes, cuts, params, t_q=0.0):
    """Critical-path formula with no arena constraint:
       C_max = max( t_q + tau + sum_i omega_i ,  max_i [ sum_{m<=i} gamma_m + sum_{m>=i} omega_m ] )."""
    ag, bg, aw, bw, tau = _P(params)
    T = len(sizes)
    S = _prefix(sizes)
    bnd = _bounds(cuts, T)
    K = len(bnd) - 1
    gam = [ag * (bnd[i + 1] - bnd[i]) + bg * (S[bnd[i + 1]] - S[bnd[i]]) for i in range(K)]
    om = [aw + bw * (S[bnd[i + 1]] - S[bnd[i]]) for i in range(K)]
    suf = [0.0] * (K + 1)
    for i in range(K - 1, -1, -1):
        suf[i] = suf[i + 1] + om[i]
    best = (t_q + tau) + suf[0]
    pre = 0.0
    for i in range(K):
        pre += gam[i]
        best = max(best, pre + suf[i])
    return best


def solve_flowshop(sizes, params, cap=None, t_q=0.0, method="deque"):
    """Optimal partition when the arena never blocks the gatherer (k = infinity, alive bytes unbounded;
    optional per-chunk cap B_i <= cap).  This is a LOWER BOUND for every k and both variants when
    cap = M (variant V) -- a certificate of how much any larger k could still gain.

    With Gam[e] = gather completion of the prefix e (independent of the partition), c_e = max(Gam[e], theta):
        W[e] = min_{b<e, S[e]-S[b]<=cap}  max(c_e, W[b]) + alpha_w + beta_w*(S[e]-S[b]).
    method='quadratic': the plain O(T^2) recurrence.
    method='deque'    : O(T): W[b] is non-decreasing, so {b: W[b] <= c_e} is a prefix [0, b0(e)] with b0
                        non-decreasing, the best candidate there is b0 itself, and beyond it the objective
                        is min of H[b] = W[b] - beta_w*S[b] over a window whose two ends only move right
                        (monotone deque).  Candidates are evaluated with the same formula as 'quadratic';
                        only the argmin selection uses H, so the two agree up to rounding (exactly on
                        dyadic data).
    Returns dict(C_max, cuts, ops).
    """
    ag, bg, aw, bw, tau = _P(params)
    T = len(sizes)
    S = _prefix(sizes)
    theta = t_q + tau
    capv = INF if cap is None else cap
    Gam = [0.0] * (T + 1)
    for e in range(1, T + 1):
        Gam[e] = ag * e + bg * S[e]
    W = [0.0] * (T + 1)
    par = [0] * (T + 1)
    ops = 0
    if method == "quadratic":
        for e in range(1, T + 1):
            c = Gam[e] if Gam[e] >= theta else theta
            best, arg = INF, -1
            for b in range(e - 1, -1, -1):
                Bc = S[e] - S[b]
                if Bc > capv:
                    break
                ops += 1
                v = (c if c >= W[b] else W[b]) + (aw + bw * Bc)
                if v < best:
                    best, arg = v, b
            W[e], par[e] = best, arg
    else:
        H = [0.0] * (T + 1)
        dq = deque()
        lo = 0
        b0 = 0
        for e in range(1, T + 1):
            hb = H[e - 1]
            while dq and H[dq[-1]] >= hb:
                dq.pop()
                ops += 1
            dq.append(e - 1)
            c = Gam[e] if Gam[e] >= theta else theta
            while b0 + 1 <= e - 1 and W[b0 + 1] <= c:
                b0 += 1
                ops += 1
            while lo < e and S[e] - S[lo] > capv:
                lo += 1
                ops += 1
            Lw = b0 + 1 if b0 + 1 > lo else lo
            while dq and dq[0] < Lw:
                dq.popleft()
                ops += 1
            best, arg = INF, -1
            if lo <= b0 <= e - 1 and W[b0] <= c:
                best = c + (aw + bw * (S[e] - S[b0]))
                arg = b0
            if dq:
                b = dq[0]
                v = (c if c >= W[b] else W[b]) + (aw + bw * (S[e] - S[b]))
                if v < best:
                    best, arg = v, b
            ops += 2
            W[e], par[e] = best, arg
            H[e] = best - bw * S[e]
    if W[T] == INF:
        return {"C_max": INF, "cuts": None, "ops": ops}
    cuts = []
    e = T
    while e > 0:
        e = par[e]
        if e > 0:
            cuts.append(e)
    cuts.reverse()
    return {"C_max": W[T], "cuts": cuts, "ops": ops}
