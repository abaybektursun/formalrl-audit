"""F1 drop-in: KL-regularised halting (soft Snell), minimax multi-depth supervision weights, stability tools (THM-F1).

numpy only. Halting is batched over leading axes (beta, a0 scalar or batch-shaped) in the input dtype (b32 / b64);
ell (..., P) losses, a (..., P-1) gate logits, lam_P = 1, prior p0 truncated geometric with hazard lam0 = sigmoid(a0).
(1) soft_snell: W_l = -beta log(lam0 e^{-ell_l/beta} + (1-lam0) e^{-W_{l+1}/beta}) in softmin form on ell - min ell:
    error O(P u Delta) for beta in [1e-8, 16] (Part C Thm 9.2); hazards a* = a0 + (W_{l+1} - ell_l)/beta; Gibbs law q*;
    W_1 = min L; dW_1/d ell = q*. The direct survival 1 - sigma(a) is REFUTED (S = 0 for a >= 6.3 / 17.4 / 37.5 in
    (1,8,7) / b32 / b64). Run halting in b32 even with (1,8,7) states (logit error bound ~1.2 there, Part A §8).
    GUARD (Part A §9): gate only if C_halt < P C_F (halting_cost) => zero regression at N = 1024 by construction.
(2) Weights on depths 1..P (Part B; eps = 1, V = (E*/eps)^2), pure Python (Fraction / sympy inputs stay exact).
    ROBUST_W for unknown k (NUMERICAL SDP, §4.6): sparse optima have E = inf at every other k when Lam >= 1 (Prop B7).
(3) rms_normalize (exact 2^-e prescale, pairwise sum; pure (1,8,7) accumulation saturates at 256 for d >= 257: REFUTED);
    post/prenorm VJPs (Thm A1); power_rho (rho ESTIMATE + rigorous lower bound on ||M^k||_2, the true k-step
    extrapolation gain, Thm A2(g)); lyapunov_certificate (Thm A5.3).
"""
import math

import numpy as np

U7, U32, U64 = 2.0 ** -8, 2.0 ** -24, 2.0 ** -53       # unit roundoffs: (1,8,7) RN, binary32, binary64
# Part B §4.6 robust defaults: ROBUST_W[(P, Lam, K)] = (w_1..w_P, minimax regret max_{1<=k<=K} E_k(w)/E_k*)
ROBUST_W = {
    (3, 0.8, 4): ((0.2710, 0.1508, 0.5782), 1.0857), (3, 0.8, 8): ((0.2861, 0.1502, 0.5637), 1.0880),
    (3, 1.0, 4): ((0.3058, 0.1661, 0.5281), 1.0972), (3, 1.0, 8): ((0.3246, 0.1652, 0.5102), 1.1003),
    (3, 1.2, 4): ((0.3259, 0.1742, 0.4999), 1.1015), (3, 1.2, 8): ((0.3429, 0.1734, 0.4837), 1.1042),
    (4, 0.8, 4): ((0.2113, 0.0860, 0.1246, 0.5781), 1.1041), (4, 0.8, 8): ((0.2344, 0.0874, 0.1230, 0.5552), 1.1056),
    (4, 1.0, 4): ((0.2475, 0.1198, 0.1226, 0.5101), 1.1290), (4, 1.0, 8): ((0.2729, 0.1254, 0.1164, 0.4852), 1.1307),
    (4, 1.2, 4): ((0.2625, 0.1392, 0.1213, 0.4770), 1.1373), (4, 1.2, 8): ((0.2861, 0.1473, 0.1142, 0.4525), 1.1389),
}


# ------------------------------------------------------------------------------------------------- (1) halting
def softplus(x):
    return np.logaddexp(0, x)                                # max(x, 0) + log1p(e^{-|x|})


def sigmoid(a):
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-np.asarray(a)))


def _col(a, v):
    return np.full(a.shape[:-1] + (1,), v, a.dtype)


def survival(a, log=False):
    """S_l = prod_{j<=l} sigma(-a_j) (rel. err gamma_{l(c_f+3)-1}) or log S_l = -sum_{j<=l} softplus(a_j); l < P."""
    a = np.asarray(a)
    return (np.concatenate([_col(a, 0), -np.cumsum(softplus(a), -1)], -1) if log
            else np.concatenate([_col(a, 1), np.cumprod(sigmoid(-a), -1)], -1))


def hazards_to_q(a):
    """Stop law q_l = S_{l-1} lam_l in log form: log q_l = -softplus(-a_l) - sum_{j<l} softplus(a_j), lam_P = 1."""
    a = np.asarray(a)
    return np.exp(survival(a, log=True) - np.concatenate([softplus(-a), _col(a, 0)], -1))


def kl_hazard(a, a0):
    """KL(q || p0) = sum_{l<P} S_{l-1} kl(lam_l || lam0), kl = lam (sp(-a0) - sp(-a)) + (1-lam) (sp(a0) - sp(a))."""
    a0 = np.asarray(a0, np.result_type(a := np.asarray(a), np.float32))[..., None]
    kl = sigmoid(a) * (softplus(-a0) - softplus(-a)) + sigmoid(-a) * (softplus(a0) - softplus(a))
    return np.sum(survival(a)[..., :-1] * kl, -1)


def soft_snell(ell, beta, a0, dtype=np.float64):
    """Optimal KL-regularised halting. Returns W (..., P) (W_1 = min_q L), hazard logits a* (..., P-1), q* (..., P)."""
    ell = np.asarray(ell, dtype)
    shift = ell.min(-1, keepdims=True)
    e, b, a0 = ell - shift, np.asarray(beta, dtype), np.asarray(a0, dtype)
    c0, c1 = b * softplus(-a0), b * softplus(a0)            # beta (-log lam0), beta (-log(1 - lam0))
    W, A = [e[..., -1]], []
    for l in range(e.shape[-1] - 2, -1, -1):
        x, y = e[..., l] + c0, W[-1] + c1
        W.append(np.minimum(x, y) - b * np.log1p(np.exp(-np.abs(x - y) / b)))
        A.append((y - x) / b)
    A = np.stack(A[::-1], -1) if A else np.zeros(e.shape[:-1] + (0,), dtype)
    return np.stack(W[::-1], -1) + shift, A, hazards_to_q(A)


def halting_loss(a, ell, beta, a0):
    """Arbitrary gate logits a (..., P-1). Returns (L, dL/d ell = q, dL/da), all exact (Thm A6.3(b))."""
    a, ell = np.asarray(a), np.asarray(ell)
    shift, dt = ell.min(-1, keepdims=True), np.result_type(a, ell, np.float32)
    e, b, a0e = ell - shift, np.asarray(beta, dt), np.asarray(a0, dt)[..., None]
    lam, mu = sigmoid(a), sigmoid(-a)
    kl = lam * (softplus(-a0e) - softplus(-a)) + mu * (softplus(a0e) - softplus(a))
    V = [e[..., -1]]
    for l in range(e.shape[-1] - 2, -1, -1):
        V.append(lam[..., l] * e[..., l] + b * kl[..., l] + mu[..., l] * V[-1])
    V = np.stack(V[::-1], -1)
    q = survival(a) * np.concatenate([lam, _col(lam, 1)], -1)
    grad_a = q[..., :-1] * mu * (e[..., :-1] - V[..., 1:] + b[..., None] * (a - a0e))
    return V[..., 0] + shift[..., 0], q, grad_a


def halting_cost(q, c_block, c_gate):
    """Expected cost C_halt = sum_l q_l (l C_F + min(l, P-1) C_g) of stop law q on {1..P}, and the guard
    use_gate = C_halt < P C_F (else run fixed depth P; guarded cost min(C_halt, P C_F))."""
    q = np.asarray(q)
    l = np.arange(1, q.shape[-1] + 1)
    c = np.sum(q * (l * c_block + np.minimum(l, q.shape[-1] - 1) * c_gate), -1)
    return c, c < q.shape[-1] * c_block


# ---------------------------------------------------------------------------------- (2) supervision weights
def _gsum(x, lo, hi, step=1):
    """sum_{j = lo, lo+step, .., hi} x^j summed directly ((1 - x^n)/(1 - x) cancels catastrophically near x = 1)."""
    return sum((x ** j for j in range(lo, hi + 1, step)), 0 * x)


def two_depth_weights(Lam, k):
    """Thm B1: (w_{P-1}, w_P) = (b, a)/(a + b), a = sum_{j=0}^k Lam^j, b = a - 1; V = (a + b)^2."""
    b = _gsum(Lam, 1, k)
    return (b / (1 + 2 * b), (1 + b) / (1 + 2 * b)), (1 + 2 * b) ** 2


def three_depth_weights(Lam, k):
    """Thm B5 (cancellation-free): weights on (P-2, P-1, P) and V_S, which is the global optimum V* for P = 3."""
    if k % 2 == 0:
        be = _gsum(Lam, 2, k, 2)
        om, V = ((1 + 2 * be) * be, 0 * be, (1 + 2 * be) * (1 + be)), (1 + 2 * be) ** 2
    else:
        q = (k + 1) // 2
        sg, sm1 = _gsum(Lam, 0, 2 * q - 2, 2), _gsum(Lam, 2, 2 * q - 2, 2)        # sigma_q, sigma_q - 1
        om, V = (Lam ** 2 * sg * (sg + sm1), Lam ** (2 * q), sg + 2 * Lam ** 2 * sg * sg), 1 + 4 * (Lam * sg) ** 2
    return tuple(o / V for o in om), V


def commensurate_weights(Lam, P, k):
    """Thm B4(4), (P-1) | k: first and last depth only, w_1 = be/(1+2be), w_P = (1+be)/(1+2be), V = (1+2be)^2."""
    assert P >= 2 and k % (P - 1) == 0
    be = _gsum(Lam ** (P - 1), 1, k // (P - 1))
    return (be / (1 + 2 * be),) + (0 * be,) * (P - 2) + ((1 + be) / (1 + 2 * be),), (1 + 2 * be) ** 2


def supervision_weights(Lam, P, k):
    """Best PROVEN weights on depths 1..P for a known offset k: (P-1)|k -> Thm B4 (optimal); P = 3 -> Thm B5 (optimal);
    P >= 4 otherwise -> Thm B5 on the last three depths (V is a proven upper bound; the SDP optimum is lower)."""
    if k % (P - 1) == 0:
        return commensurate_weights(Lam, P, k)
    w3, V = three_depth_weights(Lam, k)
    return (0 * V,) * (P - 3) + w3, V


# ------------------------------------------------------------------------------------------- (3) stability
def rn_1_8_7(x):
    """Round-to-nearest-even onto the (1,8,7) grid, returned as binary32 (bit-identical to verify/float_formats)."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((b + np.uint32(0x7FFF) + ((b >> 16) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)


def _pairwise(x):
    """Tree sum over the last axis, height ceil(log2 d) for every d (odd tails carried)."""
    while x.shape[-1] > 1:
        h = x.shape[-1] // 2
        x = np.concatenate([x[..., :h] + x[..., h:2 * h], x[..., 2 * h:]], -1)
    return x[..., 0]


def rms_normalize(x, fmt="f32"):
    """Pi(x) = sqrt(d) x/|x| over the last axis. fmt 'f64' | 'f32' | 'f187' (engine: (1,8,7) operands, exact binary32
    squares, pairwise binary32 sum, result stored in (1,8,7)). Componentwise rel. error <= gamma_{ceil(log2 d)/2+3}
    ('f32', 'f64'), <= u7 + gamma32_{ceil(log2 d)/2+5/2} (1 + u7) ('f187') (Part C Thm 7.1), barring components below
    2^-126 max|x_i|. The exact 2^-e prescale (e = exponent of max|x_i|) removes overflow / 0/0; Pi(0) = NaN."""
    dt = np.float64 if fmt == "f64" else np.float32
    x = rn_1_8_7(x) if fmt == "f187" else np.asarray(x, dt)
    z = np.ldexp(x, -np.frexp(np.max(np.abs(x), -1, keepdims=True))[1])
    with np.errstate(invalid="ignore"):
        y = z / np.sqrt(_pairwise(z * z) / dt(x.shape[-1]))[..., None]
    return rn_1_8_7(y) if fmt == "f187" else y


def dpi_apply(y, v):
    """DPi(y) v = (sqrt(d)/|y|)(v - yhat <yhat, v>). DPi(y) is symmetric, so this is also the VJP of Pi."""
    yh = y / (n := np.sqrt(np.sum(y * y, -1, keepdims=True)))
    return math.sqrt(y.shape[-1]) / n * (v - yh * np.sum(yh * v, -1, keepdims=True))


def postnorm_forward(u0, F, P, fmt="f64"):
    """u_{l+1} = Pi(y_l), y_l = u_l + F(u_l). Returns tapes us = [u_0..u_P], ys = [y_0..y_{P-1}]."""
    us, ys = [u0], []
    for _ in range(P):
        ys.append(us[-1] + F(us[-1]))
        us.append(rms_normalize(ys[-1], fmt))
    return us, ys


def postnorm_vjp(us, ys, gs, F_vjp):
    """Thm A1(a). gs[l] = direct dL/du_l (l = 0..P; None = 0); F_vjp(u, z) -> (J(u)^T z, tuple of param cotangents).
    ybar_l = DPi(y_l) ubar_{l+1};  thetabar += dF/dtheta(u_l)^T ybar_l;  ubar_l = ybar_l + J_l^T ybar_l + g_l."""
    ubar, pbar = np.zeros_like(us[0]) if gs[-1] is None else gs[-1], None
    for l in range(len(ys) - 1, -1, -1):
        ybar = dpi_apply(ys[l], ubar)
        jt, pg = F_vjp(us[l], ybar)
        ubar = ybar + jt + (0 if gs[l] is None else gs[l])
        pbar = pg if pbar is None else tuple(map(np.add, pbar, pg))
    return ubar, pbar


def prenorm_forward(x0, f, P, fmt="f64"):
    """x_{l+1} = x_l + f(Pi(x_l)); the loss and gates read u_l = Pi(x_l). Returns xs = [x_0..x_P]."""
    xs = [x0]
    for _ in range(P):
        xs.append(xs[-1] + f(rms_normalize(xs[-1], fmt)))
    return xs


def prenorm_vjp(xs, gs, f_vjp, fmt="f64"):
    """Thm A1(b) (NOT the post-norm recursion); gs[l] = direct dL/du_l, u_l = Pi(x_l). xbar_P = DPi(x_P) g_P;
    thetabar += df/dtheta(u_l)^T xbar_{l+1};  xbar_l = xbar_{l+1} + DPi(x_l) [J_l^T xbar_{l+1} + g_l]."""
    xbar, pbar = np.zeros_like(xs[0]) if gs[-1] is None else dpi_apply(xs[-1], gs[-1]), None
    for l in range(len(xs) - 2, -1, -1):
        jt, pg = f_vjp(rms_normalize(xs[l], fmt), xbar)
        xbar = xbar + dpi_apply(xs[l], jt + (0 if gs[l] is None else gs[l]))
        pbar = pg if pbar is None else tuple(map(np.add, pbar, pg))
    return xbar, pbar


def power_rho(Mv, v0, k=20):
    """k normalised power steps + AR(2) finish (2 more products) on, e.g., the post-norm tangent map at F(u*) = c u*,
    M v = P_perp (v + J v)/(1 + c), c = <u*, F(u*)>/d (Thm A2(b)). Returns (rho_est, log_gain): rho_est ESTIMATES rho(M)
    (error ~ (|lam_3|/|lam_1|)^k); log_gain = log(|M^k v0|/|v0|) <= log ||M^k||_2 is a rigorous lower bound."""
    v, lg = v0 / np.linalg.norm(v0), 0.0
    for _ in range(k):
        w = Mv(v)
        n = float(np.linalg.norm(w))
        if n == 0.0:
            return 0.0, -math.inf
        v, lg = w / n, lg + math.log(n)
    z2 = Mv(z1 := Mv(v))
    g11, g12 = float(z1 @ z1), float(z1 @ v)
    if g11 - g12 * g12 <= 1e-20 * g11:                     # z1 || v: real dominant eigenvalue, converged
        return math.sqrt(g11), lg
    al, be = np.linalg.solve([[g11, g12], [g12, 1.0]], [float(z2 @ z1), float(z2 @ v)])
    return float(np.max(np.abs(np.roots([1.0, -al, -be])))), lg


def lyapunov_certificate(m, s, L):
    """Thm A5.3 at the last training iterate: m = ||DPhi|_T||, s = step length, L = Lipschitz constant of kappa. If
    h = 2Ls/(1-m)^2 < 1 (and r_- <= the cap radius) returns h, r_minus, q, gamma = q^2: Phi(C_{r-}) in C_{r-},
    dist(Phi^k(ubar), u*) <= q^k r_-, V = dist^2 decreases by gamma. Cancellation-free r_- = 2s/((1-m)(1+sqrt(1-h))),
    q = m + L r_- (the textbook (1-m)(1-sqrt(1-h))/L loses all digits as h -> 0). None if not certified."""
    h = 2 * L * s / (1 - m) ** 2 if 0 <= m < 1 else math.inf
    if h >= 1:
        return None
    r = 2 * s / ((1 - m) * (1 + math.sqrt(1 - h)))
    return dict(h=h, r_minus=r, q=m + L * r, gamma=(m + L * r) ** 2)
