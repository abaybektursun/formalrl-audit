"""
B2 (minimax side): Gram-space accumulation of the polar factor,  Q = W_T X_0,  with the m x m recursion
in a chosen precision and the polynomial schedule chosen for Gram-space cost.

Notation.  X_0 in R^{m x n}, sigma(X_0) in [1/kappa, 1];  A_0 = X_0 X_0^T,  spectrum in [kappa^-2, 1].
Stage t applies the odd polynomial p_t(x) = x h_t(x^2) (coefficients c = (c1, c3, c5, ...)).
f = p_T o ... o p_1;  w(a) = f(sqrt a)/sqrt a  (an even polynomial of degree (prod d_t - 1)/2 in a).

Representations of the m x m recursion (all return W_hat; Q = W_hat X_0 is formed EXACTLY by the caller
-- the final contraction belongs to the precision analyst):
  R1  W_{t+1} = H_t W_t,   A_{t+1} = H_t A_t H_t,            H_t = h_t(A_t)   (Horner)
  R2  W_{t+1} = H_t W_t,   A_{t+1} = W_{t+1} (A_0 W_{t+1}^T) (recompute: self-correcting)
  R3  W = w(A_0) evaluated directly by Chebyshev-Clenshaw on the spectral interval [a_lo, 1]
  R4  R2 with S_R-style centred, round-once stages: W~ = rn(W) once per stage, A = W~ A_0 W~^T,
      H = g0 I + g1 (A - c0 I) + g2 (A - c0 I)^2,  c0 = centre of the certified interval of A.

Precisions of the m x m work:  'E' engine ((1,8,7) operands, binary32 accumulate, u = 2^-8),
'F' binary32 (u = 2^-24), 'D' binary64.
"""
from __future__ import annotations
import itertools
import math
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from float_formats import rn_1_8_7, matmul_1_8_7_acc32  # noqa: E402
from b1_chainlib import remez_odd_f64  # noqa: E402

U = {"E": 2.0 ** -8, "F": 2.0 ** -24, "D": 2.0 ** -53}
F32 = np.float32


# ----------------------------------------------------------------------------- precision contexts
def ctx(prec):
    if prec == "E":
        return F32, matmul_1_8_7_acc32, rn_1_8_7
    if prec == "F":
        return F32, (lambda a, b: np.matmul(a.astype(F32), b.astype(F32), dtype=F32)), (lambda x: x)
    if prec == "D":
        return np.float64, (lambda a, b: np.asarray(a, np.float64) @ np.asarray(b, np.float64)), (lambda x: x)
    raise ValueError(prec)


# ----------------------------------------------------------------------------- scalar chain tools
def peval(c, x):
    x = np.asarray(x, dtype=np.float64)
    y = x * x
    acc = np.zeros_like(x) + c[-1]
    for ck in reversed(c[:-1]):
        acc = acc * y + ck
    return acc * x


def heval(c, y):
    y = np.asarray(y, dtype=np.float64)
    acc = np.zeros_like(y) + c[-1]
    for ck in reversed(c[:-1]):
        acc = acc * y + ck
    return acc


def f_eval(chain, x):
    for c in chain:
        x = peval(c, x)
    return x


def w_eval(chain, a):
    """w(a) = f(sqrt a)/sqrt a, evaluated stably as prod_t h_t(phi_t(a)), phi_{t+1} = phi_t h_t(phi_t)^2."""
    a = np.asarray(a, dtype=np.float64)
    w = np.ones_like(a)
    phi = a.copy()
    for c in chain:
        h = heval(c, phi)
        w = w * h
        phi = phi * h * h
    return w


def greedy_chain(rho0, degs):
    """Greedy (stage-wise Remez) chain for a fixed degree sequence, upper-anchored gauge.
    Returns (coeff list, rho list, eps) with eps = certified exact-arithmetic error:
    sigma(f(X_0)) in [1 - eps, 1 + eps].  Optimal among all chains with these degrees (Polar Express)."""
    chain, rhos, rho = [], [rho0], rho0
    for t, d in enumerate(degs):
        if rho >= 1.0 - 1e-15:
            c, E = np.array([1.0] + [0.0] * ((d - 1) // 2)), 0.0
        else:
            c, E, _ = remez_odd_f64(rho, d)
        last = t == len(degs) - 1
        chain.append(np.asarray(c, dtype=np.float64) if last else np.asarray(c, dtype=np.float64) / (1.0 + E))
        rho = (1.0 - E) / (1.0 + E)
        rhos.append(rho)
        if last:
            return chain, rhos, float(E)
    return chain, rhos, 0.0


def stages_needed(rho0, eps, d=5, Tmax=40):
    for T in range(1, Tmax + 1):
        ch, rh, E = greedy_chain(rho0, [d] * T)
        if E <= eps:
            return T, ch, rh, E
    raise RuntimeError("no convergence")


# ----------------------------------------------------------------------------- square-product counts
def gram_squares(degs, rep="R2"):
    """Number of m x m x m products of the Gram recursion (R1, R2, R4 have the same count):
    stage t: (q_t - 1) for H_t (Horner),  +1 for W update if t > 0 (W_1 = H_0 is free),
    +2 for the A update if t < T-1 (H A H, or W (A_0 W^T)).  Total T(q+2) - 3 for constant q, T >= 2."""
    T = len(degs)
    s = 0
    for t, d in enumerate(degs):
        q = (d - 1) // 2
        s += (q - 1) + (1 if t > 0 else 0) + (2 if t < T - 1 else 0)
    return s


def rect_squares(degs):
    return sum((d - 1) // 2 - 1 for d in degs)


# ----------------------------------------------------------------------------- representations
def _horner_h(A, c, mm, I, dt):
    """h(A) = c1 I + c3 A + c5 A^2 + ... by Horner: (q - 1) products."""
    q = len(c) - 1
    if q == 0:
        return dt(c[0]) * I
    M = dt(c[q]) * A + dt(c[q - 1]) * I
    for k in range(q - 2, -1, -1):
        M = mm(A, M) + dt(c[k]) * I
    return M.astype(dt)


def _sym(M):
    return (M + M.T) * 0.5


def gram_R1(A0, chain, prec):
    dt, mm, _ = ctx(prec)
    A = np.asarray(A0, dtype=dt)
    I = np.eye(A.shape[0], dtype=dt)
    W = None
    T = len(chain)
    for t, c in enumerate(chain):
        H = _horner_h(A, c, mm, I, dt)
        W = H if W is None else mm(H, W)
        if t < T - 1:
            A = _sym(mm(H, mm(A, H))).astype(dt)
        if not np.all(np.isfinite(W)):
            return None
    return W


def gram_R2(A0, chain, prec):
    dt, mm, _ = ctx(prec)
    A0 = np.asarray(A0, dtype=dt)
    A = A0
    I = np.eye(A.shape[0], dtype=dt)
    W = None
    T = len(chain)
    for t, c in enumerate(chain):
        H = _horner_h(A, c, mm, I, dt)
        W = H if W is None else mm(H, W)
        if t < T - 1:
            A = _sym(mm(W, mm(A0, W.T))).astype(dt)
        if not np.all(np.isfinite(W)):
            return None
    return W


def centred(c, c0):
    """h(y) = sum_k c[k] y^k = sum_k g[k] (y - c0)^k (exact Taylor shift)."""
    q = len(c) - 1
    g = np.zeros(q + 1)
    for k in range(q + 1):
        for j in range(k, q + 1):
            g[k] += c[j] * math.comb(j, k) * c0 ** (j - k)
    return g


def gram_R4(A0, chain, prec, rhos):
    """Centred round-once R2 (S_R spirit).  rhos = certified lower ends (from greedy_chain)."""
    dt, mm, rn = ctx(prec)
    A0 = np.asarray(A0, dtype=dt)
    A0r = rn(A0)
    m = A0.shape[0]
    I = np.eye(m, dtype=dt)
    idx = np.arange(m)
    W = None
    for t, c in enumerate(chain):
        if W is None:
            A = A0r.astype(dt)
        else:
            Wt = rn(W).astype(dt)
            A = _sym(mm(Wt, mm(A0r, Wt.T))).astype(dt)
        lo2 = rhos[t] ** 2
        c0 = 0.5 * (lo2 + 1.0)
        g = centred(c, c0)
        R = A.copy()
        R[idx, idx] = A[idx, idx] - dt(c0)
        q = len(g) - 1
        # M = g1 R + g2 R^2 + ... + gq R^q = R (g1 I + g2 R + ...): (q - 1) products
        if q == 0:
            M = np.zeros_like(R)
        elif q == 1:
            M = dt(g[1]) * R
        else:
            K = dt(g[q]) * R + dt(g[q - 1]) * I
            for k in range(q - 2, 0, -1):
                K = mm(R, K) + dt(g[k]) * I
            M = mm(R, K)
        if W is None:
            W = (dt(g[0]) * I + M).astype(dt)
        else:
            W = (dt(g[0]) * Wt + mm(M, Wt)).astype(dt)
        if not np.all(np.isfinite(W)):
            return None
    return W


def cheb_coeffs(fun, N, lo, hi):
    """Chebyshev coefficients of a degree-N polynomial on [lo, hi] (exact up to float64 rounding)."""
    k = np.arange(N + 1)
    theta = np.pi * (k + 0.5) / (N + 1)
    x = np.cos(theta)
    y = fun(lo + (hi - lo) * (x + 1) / 2)
    c = np.array([2.0 / (N + 1) * np.sum(y * np.cos(j * theta)) for j in range(N + 1)])
    c[0] /= 2
    return c


def gram_R3(A0, chain, prec, a_lo):
    """Direct Chebyshev-Clenshaw evaluation of w(A_0) on [a_lo, 1]; N = deg w products."""
    dt, mm, _ = ctx(prec)
    N = (int(np.prod([2 * (len(c) - 1) + 1 for c in chain])) - 1) // 2
    cc = cheb_coeffs(lambda a: w_eval(chain, a), N, a_lo, 1.0)
    A0 = np.asarray(A0, dtype=dt)
    m = A0.shape[0]
    I = np.eye(m, dtype=dt)
    Tm = ((dt(2.0) * A0 - dt(a_lo + 1.0) * I) / dt(1.0 - a_lo)).astype(dt)
    b1 = np.zeros_like(A0)
    b2 = np.zeros_like(A0)
    for k in range(N, 0, -1):
        b0 = (dt(cc[k]) * I + dt(2.0) * mm(Tm, b1) - b2).astype(dt)
        b2, b1 = b1, b0
    return (dt(cc[0]) * I + mm(Tm, b1) - b2).astype(dt), N


# ----------------------------------------------------------------------------- test matrices / metrics
def spectrum(kind, m, kappa):
    if kind == "log":
        return np.logspace(0, -np.log10(kappa), m)
    if kind == "half":
        return np.r_[np.ones(m // 2), np.ones(m - m // 2) / kappa]
    if kind == "one":
        return np.r_[np.ones(m - 1), 1.0 / kappa]
    raise ValueError(kind)


def gram_from_spectrum(sig, rng):
    m = len(sig)
    U_, _ = np.linalg.qr(rng.standard_normal((m, m)))
    lam = np.asarray(sig, dtype=np.float64) ** 2
    A0 = (U_ * lam) @ U_.T
    return _sym(A0), U_, lam


def orth_err(W, A0):
    """|| W A_0 W^T - I ||_2  ==  || Q Q^T - I ||_2  for the EXACT final contraction Q = W X_0."""
    W = np.asarray(W, dtype=np.float64)
    M = W @ A0 @ W.T
    return float(np.linalg.norm(M - np.eye(len(M)), 2))


def stored_A0(A0, prec):
    """The m x m input actually seen by the recursion: E rounds A_0 to (1,8,7) inside every product,
    F stores binary32, D binary64."""
    if prec == "E":
        return rn_1_8_7(np.asarray(A0, dtype=F32)).astype(np.float64)
    if prec == "F":
        return np.asarray(A0, dtype=F32).astype(np.float64)
    return np.asarray(A0, dtype=np.float64)


def D0_term(A0, A0hat, U_, lam):
    """|| A^{-1/2} D_0 A^{-1/2} ||_2 (the backward-error amplification of Theorem G1)."""
    D = U_.T @ (A0hat - A0) @ U_
    s = 1.0 / np.sqrt(lam)
    return float(np.linalg.norm(D * s[:, None] * s[None, :], 2))


# ----------------------------------------------------------------------------- horizon formulas
def kappa_lower_bound_any(u_in, eps):
    """Theorem G2: every Gram-space algorithm whose m x m input is a normwise u_in-perturbation of A_0
    has worst-case orthogonality error >= u_in kappa^2/(1 + u_in kappa^2); so error <= eps is impossible
    (in the worst case) once kappa > sqrt(eps/((1 - eps) u_in))."""
    return math.sqrt(eps / ((1.0 - eps) * u_in))


def kappa_horizon(u_in, eps, c_eff=1.0, eps_chain=0.0, eps_rest=0.0):
    """Achievability (Theorem G1 + recursion terms): error <= eps_chain_orth + (1+e)^2 c_eff u_in kappa^2 + rest."""
    budget = eps - (2 * eps_chain + eps_chain ** 2) - eps_rest
    if budget <= 0:
        return 0.0
    return math.sqrt(budget / ((1 + eps_chain) ** 2 * c_eff * u_in))


# ----------------------------------------------------------------------------- schedule search
def best_schedule(rho0, eps_chain, cost, degset=(3, 5, 7, 9), Tmax=12, max_nodes=4000):
    """Best-first search over degree sequences: minimise cost(degs) s.t. greedy eps(degs) <= eps_chain.
    The greedy chain is optimal for each fixed degree sequence, so this is exact over sequences with
    degrees in degset and length <= Tmax (cost is monotone in appending a stage)."""
    import heapq
    best = (math.inf, None, None)
    # state: (partial cost lower bound, degs, rho)
    heap = [(0.0, (), rho0)]
    cache = {}
    nodes = 0
    while heap and nodes < max_nodes:
        lb, degs, rho = heapq.heappop(heap)
        if lb >= best[0]:
            break
        nodes += 1
        for d in degset:
            nd = degs + (d,)
            key = (round(rho, 15), d)
            if key not in cache:
                if rho >= 1 - 1e-15:
                    cache[key] = (np.array([1.0]), 0.0)
                else:
                    c, E, _ = remez_odd_f64(rho, d)
                    cache[key] = (c, E)
            _, E = cache[key]
            if E <= eps_chain:
                cst = cost(nd, final=True)
                if cst < best[0]:
                    best = (cst, nd, E)
            elif len(nd) < Tmax:
                heapq.heappush(heap, (cost(nd, final=False), nd, (1 - E) / (1 + E)))
    return best


def gram_cost_partial(degs, final):
    """Squares of a Gram prefix: if not final, the prefix's last stage still needs its A update."""
    T = len(degs)
    s = 0
    for t, d in enumerate(degs):
        q = (d - 1) // 2
        s += (q - 1) + (1 if t > 0 else 0) + (2 if (t < T - 1 or not final) else 0)
    return s


# ----------------------------------------------------------------------------- cost model
def flops_rect(m, n, degs):
    return sum(4 * m * m * n + 2 * ((d - 1) // 2 - 1) * m ** 3 for d in degs)


def flops_gram(m, n, degs, mu=1.0, r=2):
    """r rectangular m x m x n contractions (2 for plain A_0 and Q) + mu-weighted squares."""
    return r * 2 * m * m * n + mu * 2 * m ** 3 * gram_squares(degs)


def crossover_ratio(T, q, mu=1.0, r=2, P=1, replicated=False):
    """Gram (T stages of degree 2q+1, mu-weighted squares, r rect products) beats the rectangular chain with
    the same T stages iff n/m > returned value.  With replicated m x m work over P workers (per-worker
    critical path) the rectangular terms are divided by P."""
    num = mu * (T * (q + 2) - 3) - T * (q - 1)
    den = 2 * T - r
    if den <= 0:
        return math.inf
    x = num / den
    return x * P if replicated else x


def workspace_bytes(m, n, scheme, d=5):
    q = (d - 1) // 2
    if scheme == "rect":
        return 4 * (2 * m * n + max(2, q + 1) * m * m)
    if scheme == "gram_R1":
        return 4 * (2 * m * n + 4 * m * m)       # X_0, Q, A, H, W, tmp
    if scheme == "gram_R2":
        return 4 * (2 * m * n + 5 * m * m)       # X_0, Q, A_0, A, H, W, tmp
    raise ValueError(scheme)


def wire_scalars(m, T, scheme, P=4):
    k = m * (m + 1) // 2
    if scheme == "rect":
        return T * 2 * (P - 1) * k
    return 2 * (P - 1) * k                       # one all-reduce of A_0; W_T replicated; Q column-local


# ----------------------------------------------------------------------------- dispatch (zero-regression guard)
C_G_BINARY32 = 6.0     # measured worst c_G for R2/R4 with a binary32 contraction A_0 (build_b2_tables: <= 5.4)
C_G_ENGINE = 1.0       # measured worst c_G for the engine m x m recursion, kappa <= 16


def dispatch(m, n, kappa_hat, eps, prec="F", P=1, replicated=False, eps_final=0.0, mu=1.0, c_G=None):
    """Choose 'gram' or 'rect' for a target orthogonality error eps.
    Gram is chosen only if (i) it is feasible: kappa_hat <= kappa_horizon(u_prec, eps - eps_final) with the
    chain allotted eps_chain = eps/10, and (ii) its FLOPs (total, or per-worker critical path with the m x m
    work replicated over P workers) are strictly below the rectangular chain's for the same eps_chain.
    Otherwise 'rect' (the B1 chain) -- so the dispatched cost is never above the rectangular cost and the
    error target is never traded for FLOPs.  Returns (choice, cost_gram, cost_rect, feasible)."""
    if c_G is None:
        c_G = C_G_ENGINE if prec == "E" else C_G_BINARY32
    eps_chain = 0.1 * eps
    T = stages_needed(1.0 / kappa_hat, eps_chain, 5)[0]
    feasible = kappa_hat <= kappa_horizon(U[prec], eps - eps_final, c_eff=c_G, eps_chain=eps_chain)
    div = P if replicated else 1
    cost_r = T * (4 * m * m * n / div + 2 * m ** 3)
    cost_g = 4 * m * m * n / div + mu * 2 * m ** 3 * gram_squares([5] * T)
    choice = "gram" if (feasible and cost_g < cost_r) else "rect"
    return choice, cost_g, cost_r, feasible
