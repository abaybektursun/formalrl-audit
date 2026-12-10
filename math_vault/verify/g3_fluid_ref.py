"""G3 fluid closed forms (coord-4, claim R3/R5) -- reference implementation.

Model (SPEC.md section G3, fluid limit): chunk sizes B_1..B_K > 0, sum = S,
gather time b_g*B_i, wire time alpha_w + beta_w*B_i, wire release r = t_q + tau,
per-chunk cap B_i <= L (L=None: no cap).  a := alpha_w/b_g, rho := beta_w/b_g,
sigma_n := sum_{j<n} rho^j, Sigma_n := sum_{j=1}^{n-1} sigma_j.

Statements and proofs: notes/coord-4/g3_fluid_closed_form.md.
No side effects at import.  All public functions are O(K) or O(K log K) numpy.
"""
import math

import numpy as np

__all__ = ["spec_recurrence", "no_idle_chunks", "idle_budget", "optimal_K", "cmax_fluid",
           "optimal_schedule", "tq_star", "pareto_points", "sensitivities", "numeric_opt",
           "lambert_K"]


# --------------------------------------------------------------------------- spec evaluator
def spec_recurrence(B, b_g, alpha_w, beta_w, r=0.0, k=None, M=None):
    """Earliest-start recurrence of SPEC.md G3 (variant V) with gamma_i = b_g*B_i.

    k=None: no slot limit; M=None: no byte limit.  Returns (G, W) with G[0]=W[0]=0."""
    K = len(B)
    G = [0] * (K + 1)          # exact zero: keeps Fraction / mpmath inputs exact
    W = [0] * (K + 1)
    for i in range(1, K + 1):
        l, tot = i, B[i - 1]
        while l > 1 and (k is None or i - (l - 1) + 1 <= k) and (M is None or tot + B[l - 2] <= M):
            l -= 1
            tot += B[l - 1]
        G[i] = max(G[i - 1], W[l - 1]) + b_g * B[i - 1]
        W[i] = max(G[i], W[i - 1], r) + alpha_w + beta_w * B[i - 1]
    return G, W


# --------------------------------------------------------------------------- geometric sums
def _tables(rho, n):
    """sig[m] = sigma_m, Sig[m] = Sigma_m for m = 0..n (Sigma_0 = Sigma_1 = 0)."""
    p = np.empty(n + 1)
    p[0] = 0.0
    if n >= 1:
        with np.errstate(over="ignore"):
            p[1:] = np.cumsum(rho ** np.arange(n, dtype=float))
    Sg = np.zeros(n + 1)
    if n >= 2:
        with np.errstate(over="ignore", invalid="ignore"):
            Sg[2:] = np.cumsum(p[1:n])
    return p, Sg


def no_idle_chunks(S, K, b_g, alpha_w, beta_w):
    """Unique solution of b_g*B_{i+1} = alpha_w + beta_w*B_i, sum = S (Thm 1).

    B_i = rho^(i-1)*B_1 + a*sigma_{i-1},  B_1 = (S - a*Sigma_K)/sigma_K.
    Entries may be <= 0 (then K chunks are too many: K > K*)."""
    a, rho = alpha_w / b_g, beta_w / b_g
    sig, Sg = _tables(rho, K)
    B1 = (S - a * Sg[K]) / sig[K]
    return rho ** np.arange(K, dtype=float) * B1 + a * sig[:K]


def _Kstar(S, b_g, alpha_w, beta_w, L=None):
    """K* = max{K >= 1 : Phi_K < S}, Phi_K = sum_{j=0}^{K-1} min(L, a*sigma_j)   (Thm 3)."""
    if not alpha_w > 0:                          # FIX 1 (see note): K* = inf, optimum not attained
        raise ValueError("alpha_w must be > 0: for alpha_w = 0, K* = infinity (Prop. 0 of the note)")
    a, rho = alpha_w / b_g, beta_w / b_g
    Lc = math.inf if L is None else L
    Kmin = 1 if L is None else max(1, math.ceil(S / L * (1 - 1e-15)))   # FIX 3 (see note): K* >= K_min,
    Sx = S * (1 - 1e-12)                         # and exact ties Phi_{K+1} = S resolve to fewer chunks
    phi, j0, sg0, pw0, block = 0.0, 0, 0.0, 1.0, 64      # phi = Phi_{j0}, sg0 = sigma_{j0}, pw0 = rho^j0
    while True:
        with np.errstate(over="ignore", invalid="ignore"):
            pw = rho ** np.arange(block, dtype=float)
            loc = np.concatenate([[0.0], np.cumsum(pw)])                 # sigma_0..sigma_block
            terms = np.minimum(Lc, a * (sg0 + pw0 * loc[:block]))          # j = j0..j0+block-1
            cum = phi + np.cumsum(terms)                                   # Phi_{j0+1}..Phi_{j0+block}
        hit = np.nonzero(~(cum < Sx))[0]
        if hit.size:
            return max(Kmin, j0 + int(hit[0]))
        last = terms[-1]
        if last >= Lc or (rho < 1.0 and pw0 * pw[-1] < 1e-17):             # all later terms equal `last`
            return max(Kmin, j0 + block + max(1, math.ceil((Sx - cum[-1]) / last)) - 1)
        phi, j0, sg0, pw0 = float(cum[-1]), j0 + block, sg0 + pw0 * float(loc[block]), pw0 * float(pw[-1]) * rho
        block = min(2 * block, 1 << 16)


def idle_budget(S, K, b_g, alpha_w, beta_w, L=None):
    """c_K := min over K-chunk schedules of (total wire idle) = C*(K; r=0) - K*alpha_w - beta_w*S.

    Returns (c_K, B, info).  c_K = inf if K*L < S; (0.0, None, ...) if K > K* (degenerate:
    a positive K-chunk optimum does not exist; value is dominated, see Thm 2/3)."""
    a, rho = alpha_w / b_g, beta_w / b_g
    if L is not None and K * L < S * (1 - 1e-15):
        return math.inf, None, {"regime": "infeasible"}
    sig, Sg = _tables(rho, K)
    n = np.arange(1, K + 1)
    tol = 1e-12
    if L is None:
        B1 = (S - a * Sg[K]) / sig[K]
        if B1 <= 0:
            return 0.0, None, {"regime": "degenerate"}
        return b_g * B1, no_idle_chunks(S, K, b_g, alpha_w, beta_w), {"regime": "ramp", "lo": 1, "hi": K}
    # ramp (chunks 1..n no-idle) then K-n chunks at the cap
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        B1 = (S - a * Sg[n] - (K - n) * L) / sig[n]
        un = rho ** (n - 1.0) * B1 + a * sig[n - 1]          # chunk n
        un1 = rho ** (n * 1.0) * B1 + a * sig[n]             # uncapped chunk n+1
        ok = (B1 > 0) & (B1 <= L * (1 + tol)) & (un <= L * (1 + tol)) & ((n == K) | (un1 >= L * (1 - tol)))
    idx = np.nonzero(ok)[0]
    if idx.size:
        nn = int(n[idx[-1]])
        b1 = float(B1[idx[-1]])
        B = np.concatenate([rho ** np.arange(nn, dtype=float) * b1 + a * sig[:nn], np.full(K - nn, float(L))])
        return b_g * b1, B, {"regime": "ramp", "lo": 1, "hi": nn}
    # head at the cap with mid-stream wire idle (only rho < 1, L > B*), then no-idle decay
    d = (b_g - beta_w) * L - alpha_w
    if d > 0:
        q = np.arange(1, K)
        m = K - q
        Bq = (S - q * L - a * Sg[m]) / sig[m]
        ok = (Bq > (rho * L + a) * (1 - tol)) & (Bq <= L * (1 + tol))
        idx = np.nonzero(ok)[0]
        if idx.size:
            qq = int(q[idx[0]])
            bq = float(Bq[idx[0]])
            mm = K - qq
            B = np.concatenate([np.full(qq, float(L)), rho ** np.arange(mm, dtype=float) * bq + a * sig[:mm]])
            return qq * d + b_g * bq, B, {"regime": "headcap", "lo": qq + 1, "hi": K}
        if abs(K * L - S) <= tol * S:
            return K * d + alpha_w + beta_w * L, np.full(K, float(L)), {"regime": "headcap", "lo": K, "hi": K}
    return 0.0, None, {"regime": "degenerate"}


# --------------------------------------------------------------------------- optimum over K
def optimal_schedule(S, b_g, alpha_w, beta_w, r=0.0, L=None):
    """Makespan-optimal fluid schedule (k = infinity; Thm 4).

    C*(r) = beta_w*S + min_K [K*alpha_w + max(r, c_K)]; only K* (r <= c_K*) or the two
    candidates K_r = min{K : c_K <= r} and K_r - 1 can be optimal.
    Returns dict(C, K, c, B, info, mode) with mode 'path' (a gather path is critical,
    wire opens at c >= r) or 'barrier' (C = r + K*alpha_w + beta_w*S)."""
    args = (b_g, alpha_w, beta_w, L)
    Ks = _Kstar(S, *args)
    Kmin = 1 if L is None else max(1, math.ceil(S / L * (1 - 1e-15)))
    base = beta_w * S
    c, B, info = idle_budget(S, Ks, *args)
    if r <= c:
        return dict(C=base + Ks * alpha_w + c, K=Ks, c=c, B=B, info=info, mode="path", Kstar=Ks)
    lo, hi = Kmin, Ks
    while lo < hi:                               # c_K is decreasing in K
        mid = (lo + hi) // 2
        if idle_budget(S, mid, *args)[0] <= r:
            hi = mid
        else:
            lo = mid + 1
    c, B, info = idle_budget(S, lo, *args)
    best = dict(C=base + lo * alpha_w + r, K=lo, c=c, B=B, info=info, mode="barrier", Kstar=Ks)
    if lo - 1 >= Kmin:
        c2, B2, info2 = idle_budget(S, lo - 1, *args)
        C2 = base + (lo - 1) * alpha_w + c2
        if C2 <= best["C"]:
            best = dict(C=C2, K=lo - 1, c=c2, B=B2, info=info2, mode="path", Kstar=Ks)
    return best


def cmax_fluid(S, b_g, alpha_w, beta_w, r=0.0, L=None):
    """Optimal fluid makespan min_{K,B} C_max (wire release r, per-chunk cap L)."""
    return optimal_schedule(S, b_g, alpha_w, beta_w, r, L)["C"]


def optimal_K(S, b_g, alpha_w, beta_w, r=0.0, L=None):
    """Optimal chunk count (ties -> fewer chunks).  r = 0: K* = max{K : Phi_K < S}."""
    if r <= 0.0:
        return _Kstar(S, b_g, alpha_w, beta_w, L)
    return optimal_schedule(S, b_g, alpha_w, beta_w, r, L)["K"]


def lambert_K(S, b_g, alpha_w, beta_w, dps=30):
    """Real root x > 1 of a*Sigma(x) = S (no cap); K* = ceil(x) - 1  (Thm 8)."""
    import mpmath as mp
    if not alpha_w > 0:                          # FIX 1 (see note)
        raise ValueError("alpha_w must be > 0")
    with mp.workdps(dps):
        a, rho = mp.mpf(alpha_w) / b_g, mp.mpf(beta_w) / b_g
        if rho == 1:
            return (1 + mp.sqrt(1 + 8 * mp.mpf(S) / a)) / 2
        p, q = mp.log(rho), rho - 1
        c0 = 1 + S * q * q / a
        w = mp.lambertw(-(p / q) * mp.exp(-p * c0 / q), -1 if rho > 1 else 0)
        return mp.re(-c0 / q - w / p)


# --------------------------------------------------------------------------- barrier
def tq_star(S, b_g, alpha_w, beta_w, tau, L=None):
    """Largest t_q with C*(t_q + tau) = C*(tau), and phi* = bytes gathered by t_q* / S (Thm 5)."""
    sel = optimal_schedule(S, b_g, alpha_w, beta_w, tau, L)
    tq = max(0.0, sel["c"] - tau) if sel["mode"] == "path" else 0.0
    return dict(t_q=tq, phi=min(S, tq / b_g) / S, K=sel["K"], C=sel["C"], mode=sel["mode"])


def pareto_points(S, b_g, alpha_w, beta_w, tau, L=None, max_points=64):
    """Pareto-optimal (C_max, downtime) points (note, Thm 7): one per K <= K* with c_K >= tau,
    plus the barrier point K_b = min{K : c_K < tau} (t_q = 0) when it is not dominated.

    Returns list of dict(K, t_q, C, Dn, phi), K descending."""
    Ks = _Kstar(S, b_g, alpha_w, beta_w, L)
    Kmin = 1 if L is None else max(1, math.ceil(S / L * (1 - 1e-15)))
    out, kb = [], None
    for K in range(Ks, max(Kmin, Ks - max_points) - 1, -1):
        c = idle_budget(S, K, b_g, alpha_w, beta_w, L)[0]
        if c >= tau and math.isfinite(c):
            Dn = tau + K * alpha_w + beta_w * S
            out.append(dict(K=K, t_q=c - tau, C=Dn + c - tau, Dn=Dn, phi=min(S, (c - tau) / b_g) / S))
        elif c < tau:
            kb = K                               # smallest K <= K* with c_K < tau
    if kb is not None:                           # FIX 2 (see note): barrier point (t_q = 0), Thm 7
        Cb = tau + kb * alpha_w + beta_w * S
        if not out or Cb < out[0]["C"]:          # out[0] is K = kb - 1 (c_K is nonincreasing in K)
            out.insert(0, dict(K=kb, t_q=0.0, C=Cb, Dn=Cb, phi=0.0))
    return out


# --------------------------------------------------------------------------- sensitivities
def sensitivities(S, b_g, alpha_w, beta_w, r=0.0, L=None):
    """Gradient of C*(r) w.r.t. (b_g, alpha_w, beta_w, tau, S, L) on the active piece (Thm 6).

    Critical-path weights lambda_i = rho^(hi-i)/sigma_(hi-lo+1) on i in [lo, hi]."""
    sel = optimal_schedule(S, b_g, alpha_w, beta_w, r, L)
    K = sel["K"]
    if sel["mode"] == "barrier":
        return dict(b_g=0.0, alpha_w=float(K), beta_w=float(S), tau=1.0, S=beta_w, L=0.0,
                    K=K, mode="barrier", lam=None)
    rho = beta_w / b_g
    lo, hi = sel["info"]["lo"], sel["info"]["hi"]
    m = hi - lo + 1
    i = np.arange(lo, hi + 1)
    sig_m = float(np.sum(rho ** np.arange(m, dtype=float)))
    lam = rho ** (hi - i).astype(float) / sig_m
    P = np.concatenate([[0.0], np.cumsum(sel["B"])])
    mu = beta_w + b_g / sig_m
    if sel["info"]["regime"] == "ramp":
        dL = -(K - hi) * b_g / sig_m
    else:
        dL = -(lo - 1) * (mu - b_g)
    return dict(b_g=float(lam @ P[i]), alpha_w=float(lam @ (K - i + 1)), beta_w=float(lam @ (S - P[i - 1])),
                tau=0.0, S=mu, L=dL, K=K, mode="path", lam=lam)


# --------------------------------------------------------------------------- brute force
def _lp_fixed_K(S, K, b_g, alpha_w, beta_w, r, L, k):
    from scipy.optimize import linprog
    nv = 3 * K                                   # x = [B, G, W]
    rows, rhs = [], []

    def add(coefs, b):
        row = np.zeros(nv)
        for j, v in coefs:
            row[j] += v
        rows.append(row)
        rhs.append(b)

    for i in range(K):
        Bi, Gi, Wi = i, K + i, 2 * K + i
        add([(Bi, b_g), (Gi, -1.0)] + ([(Gi - 1, 1.0)] if i else []), 0.0)
        if k is not None and i - k >= 0:
            add([(2 * K + i - k, 1.0), (Bi, b_g), (Gi, -1.0)], 0.0)
        add([(Gi, 1.0), (Bi, beta_w), (Wi, -1.0)], -alpha_w)
        add([(Bi, beta_w), (Wi, -1.0)], -alpha_w - r)
        if i:
            add([(Wi - 1, 1.0), (Bi, beta_w), (Wi, -1.0)], -alpha_w)
    cost = np.zeros(nv)
    cost[-1] = 1.0
    Aeq = np.zeros((1, nv))
    Aeq[0, :K] = 1.0
    bounds = [(0.0, L)] * K + [(0.0, None)] * (2 * K)
    res = linprog(cost, A_ub=np.array(rows), b_ub=np.array(rhs), A_eq=Aeq, b_eq=[S], bounds=bounds, method="highs",
                  options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    return (res.fun, res.x[:K]) if res.status == 0 else (math.inf, None)


def _search_fixed_K(S, K, b_g, alpha_w, beta_w, r, L, k, starts, seed):
    """Derivative-free multi-start search (plus simplex grid for K <= 4) on the spec recurrence."""
    from scipy.optimize import minimize
    M = None if (k is None or L is None) else k * L
    cap = math.inf if L is None else L

    def f(B):
        if np.any(B < 0) or np.any(B > cap * (1 + 1e-12)):
            return 1e30
        return spec_recurrence(list(B), b_g, alpha_w, beta_w, r, k, M)[1][-1]

    def proj(z):                                 # free coords z -> B on the simplex
        return np.append(z, S - np.sum(z))

    if K == 1:
        return f(np.array([S])), np.array([S])
    rng = np.random.default_rng(seed)
    pts = [rng.dirichlet(np.ones(K)) * S for _ in range(starts)]
    if K <= 4:
        N = {2: 400, 3: 60, 4: 24}[K]
        grid = np.array(np.meshgrid(*[np.arange(N + 1)] * (K - 1), indexing="ij")).reshape(K - 1, -1).T
        grid = grid[grid.sum(1) <= N]
        vals = [f(proj(g * S / N)) for g in grid]
        pts += [proj(grid[j] * S / N) for j in np.argsort(vals)[:5]]
    best, bestB = math.inf, None
    for p in pts:
        res = minimize(lambda z: f(proj(z)), p[:-1], method="Nelder-Mead",
                       options=dict(xatol=1e-13 * S, fatol=1e-15, maxiter=4000 * K, maxfev=4000 * K, adaptive=True))
        if res.fun < best:
            best, bestB = res.fun, proj(res.x)
    return best, bestB


def numeric_opt(S, b_g, alpha_w, beta_w, r=0.0, L=None, k=None, Ks=None, method="lp", starts=8, seed=0):
    """Brute-force optimum over (K, B) of the spec recurrence (independent of the closed forms).

    method='lp': exact epigraph LP of the max-plus recurrence per K (slot blocking: gatherer of
    chunk i waits for W_{i-k}; byte arena assumed >= k*L).  method='search': Nelder-Mead multi-start
    (+ simplex grid for K <= 4) directly on spec_recurrence (upper bound on the optimum).
    Returns (C, K, B, {K: C_K})."""
    if Ks is None:
        Kmin = 1 if L is None else max(1, math.ceil(S / L * (1 - 1e-15)))
        Ks = range(Kmin, min(_Kstar(S, b_g, alpha_w, beta_w, L) + 3, Kmin + 60) + 1)
    table, best = {}, (math.inf, None, None)
    for K in Ks:
        if L is not None and K * L < S * (1 - 1e-15):
            continue
        if method == "lp":
            C, B = _lp_fixed_K(S, K, b_g, alpha_w, beta_w, r, L, k)
        else:
            C, B = _search_fixed_K(S, K, b_g, alpha_w, beta_w, r, L, k, starts, seed)
        table[K] = C
        if C < best[0] - 1e-12 * max(1.0, abs(C)):
            best = (C, K, B)
    return best[0], best[1], best[2], table
