"""
Noise-penalised Remez (NPR) stage solver and greedy chain synthesis for theorem B1.

Stage problem (upper-anchored gauge: certified input interval [rho, 1], ||X||_2 <= 1)
-------------------------------------------------------------------------------------
For an odd polynomial p(x) = c1 x + c3 x^3 + ... + cd x^d and a noise functional

    delta(p) = ups * sum_j w_j |c_{2j+1}|  +  eta_rel * (max_{[0,1]} p + delta(p))        (*)

(positively homogeneous of degree 1 in the coefficients), the perturbed stage maps every singular
value in [rho, 1] into [a - delta, b + delta], a = min_{[rho,1]} p, b = max_{[0,1]} p.  The stage
problem is the linear-fractional program

    Psi(rho) = max_p (a(p) - delta(p)) / (b(p) + delta(p)),

which, normalising b + delta = 1, is the semi-infinite LP

    max t   s.t.   p(x) - delta >= t  (x in [rho,1]),   p(x) + delta <= 1  (x in [0,1]),
                   delta >= ups * sum_j w_j |c_j| + eta_rel.

The second constraint is imposed on all of [0,1], so sup_{[0,1]} p = 1 - delta <= 1 < sqrt(3) holds
by construction (the "overshoot guard" of PROBLEMS.md B1), also for singular values below rho.

`solve_stage` solves the LP on a grid with exchange refinement and returns
  * a certified *achieved* ratio  r_lo  computed from the exact extrema of the returned polynomial
    (roots of p'), and
  * the LP relaxation value  r_up >= Psi(rho)  (a discretisation can only enlarge the feasible set),
so  r_lo <= Psi(rho) <= r_up  brackets the optimum.

With ups = 0 and eta_rel = eta/(1+eta) the problem reduces to the classical Remez problem and
Psi(rho) = (R_d(rho) - eta)/(1 + eta)  (the model of Theorem 1 with delta = eta * b).
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog


# ----------------------------------------------------------------------------- polynomial tools
def peval(c, x):
    """Odd polynomial c[0] x + c[1] x^3 + ...  (Horner in y = x^2)."""
    x = np.asarray(x, dtype=np.float64)
    y = x * x
    acc = np.zeros_like(x) + c[-1]
    for ck in c[-2::-1]:
        acc = acc * y + ck
    return acc * x


def critical_points(c, lo, hi):
    """Real critical points of the odd polynomial in the open interval (lo, hi), lo >= 0."""
    dc = [(2 * j + 1) * cj for j, cj in enumerate(c)]  # p'(x) = sum (2j+1) c_j y^j,  y = x^2
    while len(dc) > 1 and dc[-1] == 0.0:
        dc = dc[:-1]
    if len(dc) <= 1:
        return np.array([])
    roots = np.roots(dc[::-1])
    out = []
    for r in roots:
        if abs(r.imag) <= 1e-9 * max(1.0, abs(r.real)) and r.real > 0:
            x = float(np.sqrt(r.real))
            if lo < x < hi:
                out.append(x)
    return np.array(sorted(out))


def exact_min_max(c, lo, hi):
    """(min, argmin, max, argmax) of the odd polynomial on [lo, hi] via endpoints + critical points."""
    xs = np.concatenate(([lo, hi], critical_points(c, lo, hi)))
    v = peval(c, xs)
    i, j = int(np.argmin(v)), int(np.argmax(v))
    return float(v[i]), float(xs[i]), float(v[j]), float(xs[j])


def noise(c, ups, w, eta_rel=0.0, top=None):
    """delta(p) of (*) for a polynomial normalised so that  b + delta = top  (default: solve for it)."""
    base = ups * float(np.dot(w, np.abs(c)))
    if eta_rel == 0.0:
        return base
    if top is None:
        b = exact_min_max(c, 0.0, 1.0)[2]
        # delta = base + eta_rel (b + delta)  =>  delta = (base + eta_rel b)/(1 - eta_rel)
        return (base + eta_rel * b) / (1.0 - eta_rel)
    return base + eta_rel * top


# ----------------------------------------------------------------------------- stage LP
_PADE = {3: (1.5, -0.5), 5: (1.875, -1.25, 0.375), 7: (2.1875, -2.1875, 1.3125, -0.3125)}
_LP_OPTS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


def _finish(c, rho, d, ups, w, eta_rel, r_up, kkt=None):
    """Exact renormalisation (b + delta = 1) and certified achieved ratio of a candidate."""
    c = np.asarray(c, dtype=np.float64)
    a = exact_min_max(c, rho, 1.0)[0]
    b = exact_min_max(c, 0.0, 1.0)[2]
    base = ups * float(np.dot(w, np.abs(c)))
    s = (1.0 - eta_rel) / (b + base)          # after scaling: b' + base' + eta_rel = 1
    c = c * s; a *= s; b *= s
    delta = base * s + eta_rel
    r_lo = (a - delta) / (b + delta)
    return {"rho_in": float(rho), "d": d, "coeffs": [float(v) for v in c], "delta": float(delta),
            "a": float(a), "b": float(b), "r_lo": float(r_lo),
            "r_up": float(max(r_up, r_lo)) if r_up is not None else None, "kkt": kkt}


def _active_sets(c, rho, delta, t, slack_tol):
    """Active points of the two semi-infinite constraints for the current polynomial."""
    crit_lo = critical_points(c, rho, 1.0)
    cand_lo = np.concatenate(([rho, 1.0], crit_lo))
    L = [float(x) for x in cand_lo if peval(c, x) - delta - t <= slack_tol]
    cand_up = np.concatenate(([1.0], critical_points(c, 0.0, 1.0)))
    U = [float(x) for x in cand_up if 1.0 - delta - peval(c, x) <= slack_tol]
    return sorted(L), sorted(U)


def _polish(c, t, rho, ups, w, eta_rel, iters=30):
    """Remez-type exchange on the LP active set: solve the square system of active constraints,
    move interior active points to the exact critical points, repeat.  Returns (c, t, L, U, lam, mu)
    with KKT multipliers (lam on lower-active, mu on upper-active points), or None if the active
    set is not of the generic size k + 1 (then the LP solution is kept)."""
    k = len(c)
    powers = 2 * np.arange(k) + 1
    sgn = np.sign(c)
    if np.any((np.abs(c) < 1e-9) & (np.asarray(w) > 0) & (ups > 0)):
        return None                      # kink of the noise functional is active
    gd = ups * np.asarray(w) * sgn       # gradient of delta w.r.t. c on this orthant
    delta = float(gd @ c) + eta_rel
    L, U = _active_sets(c, rho, delta, t, 1e-6)
    if len(L) + len(U) != k + 1 or not L or not U:
        return None
    for _ in range(iters):
        VL = np.power.outer(np.array(L), powers); VU = np.power.outer(np.array(U), powers)
        Asys = np.zeros((k + 1, k + 1)); rhs = np.zeros(k + 1)
        Asys[:len(L), :k] = VL - gd; Asys[:len(L), k] = -1.0; rhs[:len(L)] = eta_rel
        Asys[len(L):, :k] = VU + gd; rhs[len(L):] = 1.0 - eta_rel
        z = np.linalg.solve(Asys, rhs)
        c_new, t_new = z[:k], float(z[k])
        if np.any(np.sign(c_new) != sgn):
            return None
        crit = critical_points(c_new, 0.0, 1.0)
        if len(crit) == 0:
            return None
        snap = lambda x: x if x in (rho, 1.0) else float(crit[np.argmin(np.abs(crit - x))])
        L_new, U_new = [snap(x) for x in L], [snap(x) for x in U]
        move = max(abs(a - b) for a, b in zip(L + U, L_new + U_new))
        c, t, L, U = c_new, t_new, L_new, U_new
        if move < 1e-15:
            break
    # KKT multipliers:  sum_L lam (-v + gd) + sum_U mu (v + gd) = 0,  sum_L lam = 1
    VL = np.power.outer(np.array(L), powers); VU = np.power.outer(np.array(U), powers)
    K = np.zeros((k + 1, k + 1)); r = np.zeros(k + 1); r[k] = 1.0
    K[:k, :len(L)] = (-VL + gd).T; K[:k, len(L):] = (VU + gd).T; K[k, :len(L)] = 1.0
    mult = np.linalg.solve(K, r)
    return c, t, L, U, mult[:len(L)], mult[len(L):]


def solve_stage(rho, d=5, ups=0.0, w=None, eta_rel=0.0, n_grid=160, tol=1e-12, max_iter=40):
    """Solve the NPR stage problem on [rho, 1].

    Returns a dict: normalised coefficients (b + delta = 1), delta, a, b,
      r_lo  certified achieved ratio (exact extrema of the returned polynomial),
      r_up  upper bound on Psi(rho) (LP relaxation value; equals r_lo when the KKT certificate holds),
      kkt   None or {"L","U","lam","mu","min_mult"}: active points and multipliers of the convex
            program at the returned polynomial; min_mult >= 0 together with exact feasibility is a
            global-optimality certificate.
    """
    q = (d - 1) // 2
    k = q + 1
    w = np.zeros(k) if w is None else np.asarray(w, dtype=np.float64)
    assert len(w) == k and 0.0 < rho <= 1.0
    # always-available certified candidates: identity (zero noise if w[0] = 0) and the scaled Pade /
    # Newton-Schulz polynomial of degree d; used when the interval is degenerate or the LP fails.
    ident = np.zeros(k); ident[0] = 1.0
    pade = np.array(_PADE[d]) * (2.0 / (1.0 + rho)) ** (2 * np.arange(k) + 1)
    fallback = [_finish(cc, rho, d, ups, w, eta_rel, None) for cc in (ident, pade)]
    if 1.0 - rho < 1e-7:      # E_d(rho) is below binary64 resolution
        return max(fallback, key=lambda s_: s_["r_lo"])
    nv = 2 * k + 2                      # variables: c (k), e (k) = |c|, delta, t
    i_d, i_t = 2 * k, 2 * k + 1
    th = (np.arange(n_grid) + 0.5) * np.pi / n_grid
    g_lo = list(0.5 * (1 + rho) - 0.5 * (1 - rho) * np.cos(th)) + [rho, 1.0]
    g_up = list(0.5 - 0.5 * np.cos(th)) + [1.0]
    powers = np.arange(k) * 2 + 1

    def rows(xs, sign):
        V = np.power.outer(np.asarray(xs, dtype=np.float64), powers)  # p(x) = V c
        R = np.zeros((len(xs), nv))
        R[:, :k] = sign * V
        return R

    res = None
    for _ in range(max_iter):
        A_lo = rows(g_lo, -1.0); A_lo[:, i_d] = 1.0; A_lo[:, i_t] = 1.0      # -p + delta + t <= 0
        A_up = rows(g_up, +1.0); A_up[:, i_d] = 1.0                           #  p + delta <= 1
        A_abs = np.zeros((2 * k, nv))
        for j in range(k):
            A_abs[2 * j, j] = 1.0; A_abs[2 * j, k + j] = -1.0                 #  c_j - e_j <= 0
            A_abs[2 * j + 1, j] = -1.0; A_abs[2 * j + 1, k + j] = -1.0        # -c_j - e_j <= 0
        A_n = np.zeros((1, nv)); A_n[0, k:2 * k] = ups * w; A_n[0, i_d] = -1.0  # ups w.e - delta <= -eta_rel
        A_ub = np.vstack([A_lo, A_up, A_abs, A_n])
        b_ub = np.concatenate([np.zeros(len(g_lo)), np.ones(len(g_up)), np.zeros(2 * k), [-eta_rel]])
        cost = np.zeros(nv); cost[i_t] = -1.0
        bounds = [(None, None)] * k + [(0, None)] * k + [(0, None), (-1.0, 1.0)]
        res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs", options=_LP_OPTS)
        if not res.success:   # near-degenerate intervals: retry with the solver's default tolerances
            res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return max(fallback, key=lambda s_: s_["r_lo"])
        c = res.x[:k]; delta = res.x[i_d]; t = res.x[i_t]
        a, xa, _, _ = exact_min_max(c, rho, 1.0)
        _, _, b, xb = exact_min_max(c, 0.0, 1.0)
        viol = max(t + delta - a, b + delta - 1.0)
        if viol <= tol:
            break
        g_lo.append(xa); g_up.append(xb)
    c = np.array(res.x[:k]); r_up = float(res.x[i_t])
    out = _finish(c, rho, d, ups, w, eta_rel, r_up)
    try:
        pol = _polish(c, r_up, rho, ups, w, eta_rel)
    except np.linalg.LinAlgError:   # degenerate active set: keep the LP solution
        pol = None
    if pol is not None:
        c2, _, L, U, lam, mu = pol
        cand = _finish(c2, rho, d, ups, w, eta_rel, r_up)
        min_mult = float(min(np.min(lam), np.min(mu)))
        if cand["r_lo"] >= out["r_lo"] - 1e-13:
            cand["kkt"] = {"L": L, "U": U, "lam": [float(v) for v in lam],
                           "mu": [float(v) for v in mu], "min_mult": min_mult}
            if min_mult >= 0.0:
                cand["r_up"] = max(cand["r_lo"], min(cand["r_up"], cand["r_lo"] + 1e-12))
            out = cand
    best_fb = max(fallback, key=lambda s_: s_["r_lo"])
    if best_fb["r_lo"] > out["r_lo"]:      # never return something worse than a trivial candidate
        best_fb["r_up"] = out["r_up"]
        out = best_fb
    return out


def solve_stage_unguarded(rho, d=5, ups=0.0, w=None, n_grid=160, tol=1e-12, max_iter=40):
    """The stage problem WITHOUT the overshoot guard: the upper constraint p + delta <= 1 is imposed on
    the certified interval [rho, 1] only (instead of [0, 1]).  Its value Psi~(rho) >= Psi(rho) is the
    quantity that the adversary argument of Theorem 1(2) bounds.  Returns
      r_up   LP value on the final grid (a relaxation, hence an upper bound on Psi~(rho)),
      r_lo   achieved unguarded ratio of the returned polynomial (exact extrema on [rho, 1]),
      sup_below  max of the returned polynomial on [0, rho] (normalised so that max on [rho,1] + delta = 1).
    """
    q = (d - 1) // 2
    k = q + 1
    w = np.zeros(k) if w is None else np.asarray(w, dtype=np.float64)
    nv = 2 * k + 2
    i_d, i_t = 2 * k, 2 * k + 1
    th = (np.arange(n_grid) + 0.5) * np.pi / n_grid
    g = list(0.5 * (1 + rho) - 0.5 * (1 - rho) * np.cos(th)) + [rho, 1.0]
    g_lo, g_up = list(g), list(g)
    powers = np.arange(k) * 2 + 1
    res = None
    for _ in range(max_iter):
        def rows(xs, sign):
            R = np.zeros((len(xs), nv))
            R[:, :k] = sign * np.power.outer(np.asarray(xs, dtype=np.float64), powers)
            return R
        A_lo = rows(g_lo, -1.0); A_lo[:, i_d] = 1.0; A_lo[:, i_t] = 1.0
        A_up = rows(g_up, +1.0); A_up[:, i_d] = 1.0
        A_abs = np.zeros((2 * k, nv))
        for j in range(k):
            A_abs[2 * j, j] = 1.0; A_abs[2 * j, k + j] = -1.0
            A_abs[2 * j + 1, j] = -1.0; A_abs[2 * j + 1, k + j] = -1.0
        A_n = np.zeros((1, nv)); A_n[0, k:2 * k] = ups * w; A_n[0, i_d] = -1.0
        A_ub = np.vstack([A_lo, A_up, A_abs, A_n])
        b_ub = np.concatenate([np.zeros(len(g_lo)), np.ones(len(g_up)), np.zeros(2 * k), [0.0]])
        cost = np.zeros(nv); cost[i_t] = -1.0
        bounds = [(None, None)] * k + [(0, None)] * k + [(0, None), (-1.0, 1.0)]
        res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs", options=_LP_OPTS)
        if not res.success:
            res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return None
        c = res.x[:k]; delta = res.x[i_d]; t = res.x[i_t]
        a, xa, b, xb = exact_min_max(c, rho, 1.0)
        if max(t + delta - a, b + delta - 1.0) <= tol:
            break
        g_lo.append(xa); g_up.append(xb)
    c = np.array(res.x[:k])
    a, _, b, _ = exact_min_max(c, rho, 1.0)
    delta = float(ups * np.dot(w, np.abs(c)))
    return {"coeffs": [float(v) for v in c], "r_up": float(res.x[i_t]), "r_lo": float((a - delta) / (b + delta)),
            "sup_below": float(exact_min_max(c, 0.0, rho)[2] / (b + delta)), "b": float(b / (b + delta))}


def greedy_chain(rho0, T, d=5, ups=0.0, w=None, eta_rel=0.0, recentre_last=True):
    """Greedy NPR chain: stage t is the NPR optimum for the certified interval [rho_{t-1}, 1].
    Returns (stages, eps_T) where eps_T = (1 - rho_T)/(1 + rho_T) is the certified final error
    (None if certification is lost, i.e. some rho_t <= 0).  The last stage is rescaled by
    2/(1 + rho_T) so that the certified interval is [1 - eps_T, 1 + eps_T]."""
    stages, rho = [], rho0
    for t in range(T):
        st = solve_stage(rho, d=d, ups=ups, w=w, eta_rel=eta_rel)
        stages.append(st)
        rho = st["r_lo"]
        if rho <= 0.0:
            return stages, None
        if rho >= 1.0 - 1e-15:
            break
    eps = (1.0 - rho) / (1.0 + rho)
    if recentre_last:
        s = 2.0 / (1.0 + rho)
        stages[-1] = dict(stages[-1], coeffs_centred=[v * s for v in stages[-1]["coeffs"]], scale_last=s)
    return stages, eps


def certify_chain(coeff_list, rho0, ups=0.0, w=None, eta_rel=0.0):
    """Certified interval propagation for an ARBITRARY chain (coefficients for input top = 1 at
    stage 1; later stages are applied to the un-normalised output of the previous one).
    Returns the list of certified intervals [(lo, hi), ...]; (None, hi) once 0 is reachable."""
    lo, hi = rho0, 1.0
    out = []
    for c in coeff_list:
        c = np.asarray(c, dtype=np.float64)
        k = len(c)
        wv = np.zeros(k) if w is None else np.asarray(w, dtype=np.float64)
        a = exact_min_max(c, lo, hi)[0]
        b = exact_min_max(c, 0.0, hi)[2]
        # noise functional evaluated covariantly at input scale hi:  |c_j| hi^(2j+1)
        base = ups * float(np.dot(wv, np.abs(c) * hi ** (2 * np.arange(k) + 1)))
        delta = (base + eta_rel * b) / (1.0 - eta_rel)
        lo, hi = a - delta, b + delta
        out.append((lo, hi))
        if lo <= 0.0:
            out[-1] = (None, hi)
            break
    return out


# ----------------------------------------------------------------------------- exact stall / horizon / floor
def stall_margins(rho, ups, w):
    """Theorem 2 quantities  g_j(rho) - ups * w_{2j+1}  with  g_j(rho) = rho (1 - rho^{2j}) / (1 + rho),
    j = 1..q.  (Assumes w[0] = 0, eta_rel = 0.)  The identity stage is NPR-optimal, i.e.
    Psi(rho) = rho, iff every margin is <= 0; otherwise Psi(rho) > rho."""
    w = np.asarray(w, dtype=np.float64)
    js = np.arange(1, len(w))
    return rho * (1.0 - rho ** (2 * js)) / (1.0 + rho) - ups * w[1:]


def progress_interval(ups, w, tol=1e-15):
    """Closed-form certified horizon and floor.  Returns (rho_minus, rho_plus): the progress set
    {rho : Psi(rho) > rho} is the union over j of the intervals {g_j > ups w_{2j+1}}; this returns
    its convex hull endpoints (the union is an interval whenever the j-intervals overlap, which is
    checked by the caller if needed), or None if the set is empty.  For the cubic term alone,
        rho_pm = (1 +- sqrt(1 - 4 ups w_3)) / 2,   kappa_cert = 1 / rho_minus,
        eps_floor = (1 - rho_plus) / (1 + rho_plus)."""
    w = np.asarray(w, dtype=np.float64)
    los, his = [], []
    for j in range(1, len(w)):
        target = ups * w[j]
        g = lambda r: r * (1.0 - r ** (2 * j)) / (1.0 + r) - target
        # g_j is strictly concave on [0,1] with g_j(0) = g_j(1) = 0: locate its maximiser by golden search
        a, b = 0.0, 1.0
        gr = (np.sqrt(5.0) - 1.0) / 2.0
        for _ in range(200):
            c1, c2 = b - gr * (b - a), a + gr * (b - a)
            if g(c1) < g(c2):
                a = c1
            else:
                b = c2
        xm = 0.5 * (a + b)
        if g(xm) <= 0.0:
            continue

        def bisect(lo, hi):
            flo = g(lo)
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if (g(mid) > 0) == (flo > 0):
                    lo = mid
                else:
                    hi = mid
                if hi - lo <= tol:
                    break
            return 0.5 * (lo + hi)
        los.append(bisect(0.0, xm)); his.append(bisect(xm, 1.0))
    if not los:
        return None
    return min(los), max(his)


# ----------------------------------------------------------------------------- scheme S_R (round-once, centred)
def sr_noise_terms(c, rho, ups, pre):
    """First-order post-noise of the round-once centred scheme S_R for the stage polynomial with
    monomial coefficients c = (c1, c3[, c5]) on the certified input interval [rho, 1]:

        X~ = rn(X)                      sigma(X~) in [l', u'] = [rho - pre, 1 + pre]
        A  = X~ X~^T,  R = A - c0 I,    c0 = (l'^2 + u'^2)/2,  r = (u'^2 - l'^2)/2 >= ||R||_2
        M  = g1 R + g2 R^2 = h(A) - h(c0) I,   h(y) = c1 + c3 y + c5 y^2
        X+ = h(c0) X~ + M X~
        delta_post = ups * u' * ( sup_{y in [l'^2, u'^2]} |h(y) - h(c0)|  +  2 |c5| r^2 )

    Returns (delta_post, c0, r, l', u', supM)."""
    lp, up = rho - pre, 1.0 + pre
    ylo, yhi = lp * lp, up * up
    c0, r = 0.5 * (ylo + yhi), 0.5 * (yhi - ylo)
    c3 = c[1]
    c5 = c[2] if len(c) > 2 else 0.0
    f = lambda y: c3 * (y - c0) + c5 * (y * y - c0 * c0)
    cands = [ylo, yhi]
    if c5 != 0.0:
        yv = -c3 / (2.0 * c5)
        if ylo < yv < yhi:
            cands.append(yv)
    supM = max(abs(f(y)) for y in cands)
    return ups * up * (supM + 2.0 * abs(c5) * r * r), c0, r, lp, up, supM


def solve_stage_sr(rho, d=5, ups=0.0, pre=None, n_grid=160, tol=1e-12, max_iter=40):
    """NPR stage problem for scheme S_R (d in {3,5}).  `ups` is the effective spectral rounding
    level of the operand rounding (omega * u); `pre` (default ups) is the relative inflation of the
    singular-value interval caused by rounding the stage input once.

    Returns dict with normalised monomial coefficients (b + delta = 1), the centre c0, the centred
    coefficients (g0, g1, g2), delta, a, b, r_lo, r_up; or None if rho - pre <= 0."""
    assert d in (3, 5)
    pre = ups if pre is None else pre
    k = (d + 1) // 2
    lp, up = rho - pre, 1.0 + pre
    if lp <= 0.0:
        return None
    ylo, yhi = lp * lp, up * up
    c0, r = 0.5 * (ylo + yhi), 0.5 * (yhi - ylo)
    powers = 2 * np.arange(k) + 1
    # variables: c (k), e5 = |c5| (1), mu (1), delta (1), t (1)
    nv = k + 4
    i_e, i_mu, i_d, i_t = k, k + 1, k + 2, k + 3
    th = (np.arange(n_grid) + 0.5) * np.pi / n_grid
    g_lo = list(0.5 * (up + lp) - 0.5 * (up - lp) * np.cos(th)) + [lp, up]
    g_up = list(0.5 * up * (1 - np.cos(th))) + [up]
    g_y = list(c0 - r * np.cos(th)) + [ylo, yhi]

    def lrow(y):  # h(y) - h(c0) as a linear functional of c
        row = np.zeros(k)
        row[1] = y - c0
        if k > 2:
            row[2] = y * y - c0 * c0
        return row

    res = None
    for _ in range(max_iter):
        rows, rhs = [], []
        for x in g_lo:                                   # -p + delta + t <= 0
            rr = np.zeros(nv); rr[:k] = -(x ** powers); rr[i_d] = 1.0; rr[i_t] = 1.0
            rows.append(rr); rhs.append(0.0)
        for x in g_up:                                   #  p + delta <= 1
            rr = np.zeros(nv); rr[:k] = x ** powers; rr[i_d] = 1.0
            rows.append(rr); rhs.append(1.0)
        for y in g_y:                                    # |h(y) - h(c0)| <= mu
            for sg in (1.0, -1.0):
                rr = np.zeros(nv); rr[:k] = sg * lrow(y); rr[i_mu] = -1.0
                rows.append(rr); rhs.append(0.0)
        if k > 2:                                        # |c5| <= e5
            for sg in (1.0, -1.0):
                rr = np.zeros(nv); rr[2] = sg; rr[i_e] = -1.0
                rows.append(rr); rhs.append(0.0)
        rr = np.zeros(nv); rr[i_mu] = ups * up; rr[i_e] = ups * up * 2.0 * r * r; rr[i_d] = -1.0
        rows.append(rr); rhs.append(0.0)                 # ups u' (mu + 2 r^2 e5) <= delta
        cost = np.zeros(nv); cost[i_t] = -1.0
        bounds = [(None, None)] * k + [(0, None), (0, None), (0, None), (-1.0, 1.0)]
        res = linprog(cost, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=bounds, method="highs",
                      options=_LP_OPTS)
        if not res.success:
            res = linprog(cost, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=bounds, method="highs")
        if not res.success:
            raise RuntimeError(f"S_R LP failed at rho={rho!r}: {res.message}")
        c = res.x[:k]; delta = res.x[i_d]; t = res.x[i_t]
        a, xa, _, _ = exact_min_max(c, lp, up)
        _, _, b, xb = exact_min_max(c, 0.0, up)
        dpost = sr_noise_terms(c, rho, ups, pre)[0]
        viol = max(t + delta - a, b + delta - 1.0, dpost - delta)
        if viol <= tol:
            break
        g_lo.append(xa); g_up.append(xb)
        if k > 2 and c[2] != 0.0:
            yv = -c[1] / (2.0 * c[2])
            if ylo < yv < yhi:
                g_y.append(yv)
    c = np.array(res.x[:k]); r_up = float(res.x[i_t])
    # exact renormalisation b + delta = 1
    a = exact_min_max(c, lp, up)[0]
    b = exact_min_max(c, 0.0, up)[2]
    dpost = sr_noise_terms(c, rho, ups, pre)[0]
    s = 1.0 / (b + dpost)
    c = c * s; a *= s; b *= s; dpost *= s
    r_lo = (a - dpost) / (b + dpost)
    c3 = c[1]; c5 = c[2] if k > 2 else 0.0
    g = (c[0] + c3 * c0 + c5 * c0 * c0, c3 + 2.0 * c0 * c5, c5)
    return {"rho_in": float(rho), "d": d, "coeffs": [float(v) for v in c], "centre": float(c0),
            "g": [float(v) for v in g], "delta": float(dpost), "a": float(a), "b": float(b),
            "r_lo": float(r_lo), "r_up": float(max(r_up, r_lo)), "pre": float(pre)}
