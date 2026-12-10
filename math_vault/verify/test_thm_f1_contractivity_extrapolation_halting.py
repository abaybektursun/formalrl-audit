"""Gate-2 machine verification for THM-F1 — F1 (RMS-normalised iterations; stability, supervision weights, halting).

Merged by coordinator math-swarm-3-stochastic-dynamical from self-contained part files (sources listed in the
PART banners below; colliding top-level helper names are prefixed with the part tag). Each part is exact enumeration,
exact rational/SymPy arithmetic, 50-80 digit mpmath, or binary64/binary32/(1,8,7) rounding experiments with asserted
bounds; no Monte Carlo tolerance is used for any identity. Run: pytest -q verify/test_thm_f1_contractivity_extrapolation_halting.py
"""
from __future__ import annotations


# ====================================================================================================
# PART [f1a]  (merged from scratch/coord-3/f1-dynamics/test_f1_dynamics.py)
# ====================================================================================================
"""F1 Part A -- spectral stability, extrapolation, exact adjoints and KL-regularised halting for iterated
RMS-normalised recurrent blocks.  Self-contained pytest file (numpy / scipy / sympy / mpmath only).

Models (Pi(x) = sqrt(d) x/|x|):
  post-norm : u_{l+1} = Pi(u_l + F(u_l))            on the sphere |u| = sqrt(d)
  pre-norm  : x_{l+1} = x_l + f(Pi(x_l))            in R^d, loss / gate read Pi(x_l)
  halting   : lam_l = sigmoid(<w,u_l>+b), q_l = lam_l prod_{j<l}(1-lam_j), lam_P = 1

Every test is deterministic.  Statements proved in PART_A.md are referenced by section (S1..S6).
"""
import functools
from fractions import Fraction
from math import gcd, pi

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import brentq
from scipy.special import loggamma

# --------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------


def _f1a_mp80(fn):
    """Run a test at 80 significant digits and restore the global mpmath precision afterwards."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with mp.workdps(80):
            return fn(*args, **kwargs)

    return wrapper


def _f1a_pi(y):
    """RMS-sphere projection.  Written without abs()/conj() so that complex-step differentiation is valid."""
    return np.sqrt(y.shape[0]) * y / np.sqrt(np.sum(y * y))


def _f1a_pi_safe(y):
    """Overflow/underflow-safe variant (pre-scales by max|y_i|); identical to _f1a_pi in exact arithmetic."""
    y = np.asarray(y, dtype=float)
    s = np.max(np.abs(y))
    z = y / s
    return np.sqrt(y.shape[0]) * z / np.sqrt(np.sum(z * z))


def _f1a_dpi_apply(y, v):
    """DPi(y) v = (sqrt(d)/|y|) (v - yhat <yhat, v>); DPi(y) is symmetric, so this is also the adjoint."""
    n = np.sqrt(np.sum(y * y))
    yh = y / n
    return np.sqrt(y.shape[0]) / n * (v - yh * np.dot(yh, v))


def _f1a_block(u, W1, W2):
    return W2 @ np.tanh(W1 @ u)


def _f1a_planted(d, r, c, scale, seed):
    """tanh block F(u) = W2 tanh(W1 u) with a planted radial eigen-relation F(u*) = c u*, |u*| = sqrt(d)."""
    rng = np.random.default_rng(seed)
    ustar = _f1a_pi(rng.normal(size=d))
    W1 = rng.normal(size=(r, d)) / np.sqrt(d)
    W2 = scale * rng.normal(size=(d, r)) / np.sqrt(r)
    h = np.tanh(W1 @ ustar)
    W2 = W2 + np.outer(c * ustar - W2 @ h, h) / (h @ h)
    return ustar, W1, W2


def _f1a_tbasis(ustar):
    """Orthonormal basis B (d x (d-1)) of the tangent space T = u*-perp."""
    d = ustar.size
    Q, _ = np.linalg.qr(np.column_stack([ustar, np.eye(d)[:, : d - 1]]))
    return Q[:, 1:]


def _f1a_jac(ustar, W1, W2):
    h = np.tanh(W1 @ ustar)
    return W2 @ ((1 - h * h)[:, None] * W1)


def _f1a_cpair(re, im):
    return np.array([[re, -im], [im, re]])


def _f1a_blockdiag(*blocks):
    n = sum(b.shape[0] for b in blocks)
    K = np.zeros((n, n))
    i = 0
    for b in blocks:
        K[i : i + b.shape[0], i : i + b.shape[0]] = b
        i += b.shape[0]
    return K


def _f1a_ctrl_block(d, K, c, k1, k2, seed):
    """Block with prescribed tangent compression:  f(u) = c u + B (K - c I) B^T u + |B^T u|^2 (k1 w0 + k2 B B^T u).
    f(u*) = c u*, B^T Df(u*) B = K exactly; k1-term is even, k2-term is odd (k1 = 0 gives an odd block)."""
    rng = np.random.default_rng(seed)
    ustar = _f1a_pi(rng.normal(size=d))
    B = _f1a_tbasis(ustar)
    w0 = rng.normal(size=d)
    C = B @ (K - c * np.eye(d - 1)) @ B.T

    def f(u):
        z = B.T @ u
        n2 = z @ z
        return c * u + C @ u + k1 * n2 * w0 + k2 * n2 * (B @ z)

    return ustar, B, f


def _f1a_ar_rate(E, p=2):
    """Trajectory-only rate estimate: least-squares AR(p) fit e_{l+p} = sum_j a_j e_{l+p-1-j}; returns max |root|."""
    E = E / np.max(np.linalg.norm(E, axis=1))
    n = E.shape[0]
    X = np.stack([E[p - 1 - j : n - 1 - j].ravel() for j in range(p)], axis=1)
    coef, *_ = np.linalg.lstsq(X, E[p:].ravel(), rcond=None)
    return float(np.max(np.abs(np.roots(np.concatenate([[1.0], -coef])))))


def _f1a_fd4(fun, h):
    """4th-order central difference of a scalar function of one real perturbation parameter."""
    return (-fun(2 * h) + 8 * fun(h) - 8 * fun(-h) + fun(-2 * h)) / (12 * h)


def _f1a_fd6(fun, h):
    """Richardson-extrapolated central difference (6th order): (16 D4(h/2) - D4(h))/15.
    Needed because stiff directions (W1 entries feeding a 3-4 step expanding recursion) have f^(5) ~ 1e8, for which
    plain D4 at h = 1e-3 carries a 5e-6 truncation error although the adjoint itself is exact (complex step 1e-15)."""
    return (16.0 * _f1a_fd4(fun, h / 2) - _f1a_fd4(fun, h)) / 15.0


# ---- halting loss, policy-value recursion and direct cotangents -------------------------------------------


def _f1a_sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


def _f1a_halting_loss(us_read, w, b, tgt, beta, lam0):
    """L = sum_l q_l ell_l + beta KL(q || p0);  us_read = [u_1..u_P];  ell_l = |u_l - tgt|^2/2;  lam_P = 1."""
    P = len(us_read)
    ell = [0.5 * np.sum((u - tgt) ** 2) for u in us_read]
    a = [np.dot(w, us_read[l]) + b for l in range(P - 1)]
    lam = [_f1a_sigmoid(al) for al in a] + [1.0]
    S, L, Sprev = 1.0, 0.0, []
    for l in range(P):
        Sprev.append(S)
        q = lam[l] * S
        p0 = (lam0 if l < P - 1 else 1.0) * (1 - lam0) ** l
        L = L + q * ell[l] + beta * q * np.log(q / p0)
        S = S * (1 - lam[l])
    return L, dict(ell=ell, a=a, lam=lam, Sprev=Sprev)


def _f1a_direct_cotangents(us_read, w, b, tgt, beta, lam0):
    """abar_l = dL/da_l = S_{l-1} lam_l (1-lam_l) [ell_l - V_{l+1} + beta (a_l - a_0)]   (S6, non-optimal q)
    g_l    = direct dL/du_l = q_l grad ell_l(u_l) + abar_l w."""
    P = len(us_read)
    L, c = _f1a_halting_loss(us_read, w, b, tgt, beta, lam0)
    ell, a, lam, Sprev = c["ell"], c["a"], c["lam"], c["Sprev"]
    a0 = np.log(lam0 / (1 - lam0))
    V = [None] * P
    V[P - 1] = ell[P - 1]
    for l in range(P - 2, -1, -1):
        kl = lam[l] * np.log(lam[l] / lam0) + (1 - lam[l]) * np.log((1 - lam[l]) / (1 - lam0))
        V[l] = lam[l] * ell[l] + beta * kl + (1 - lam[l]) * V[l + 1]
    abar = [Sprev[l] * lam[l] * (1 - lam[l]) * (ell[l] - V[l + 1] + beta * (a[l] - a0)) for l in range(P - 1)]
    g = []
    for l in range(P):
        gl = lam[l] * Sprev[l] * (us_read[l] - tgt)
        if l < P - 1:
            gl = gl + abar[l] * w
        g.append(gl)
    return L, V, g, abar


def _f1a_post_forward(u0, W1, W2, P):
    us, ys = [u0], []
    for _ in range(P):
        y = us[-1] + _f1a_block(us[-1], W1, W2)
        ys.append(y)
        us.append(_f1a_pi(y))
    return us, ys


def _f1a_post_loss(u0, W1, W2, w, b, tgt, beta, lam0, P):
    us, _ = _f1a_post_forward(u0, W1, W2, P)
    return _f1a_halting_loss(us[1:], w, b, tgt, beta, lam0)[0]


def _f1a_post_adjoint(u0, W1, W2, w, b, tgt, beta, lam0, P):
    """S1 post-norm reverse sweep:  ybar_l = DPi(y_l) ubar_{l+1};  ubar_l = (I + J_l)^T ybar_l (+ direct g_l)."""
    us, ys = _f1a_post_forward(u0, W1, W2, P)
    L, _, g, abar = _f1a_direct_cotangents(us[1:], w, b, tgt, beta, lam0)
    W1b, W2b = np.zeros_like(W1), np.zeros_like(W2)
    ubar = np.zeros_like(u0)
    for l in range(P - 1, -1, -1):
        ubar = ubar + g[l]
        ybar = _f1a_dpi_apply(ys[l], ubar)
        h = np.tanh(W1 @ us[l])
        W2b += np.outer(ybar, h)
        v = (1 - h * h) * (W2.T @ ybar)
        W1b += np.outer(v, us[l])
        ubar = ybar + W1.T @ v
    wb = sum(abar[l] * us[l + 1] for l in range(P - 1))
    return L, dict(z0=ubar, W1=W1b, W2=W2b, w=wb, b=np.array(sum(abar)))


def _f1a_pre_forward(x0, W1, W2, P):
    xs = [x0]
    for _ in range(P):
        xs.append(xs[-1] + _f1a_block(_f1a_pi(xs[-1]), W1, W2))
    return xs


def _f1a_pre_loss(x0, W1, W2, w, b, tgt, beta, lam0, P):
    xs = _f1a_pre_forward(x0, W1, W2, P)
    return _f1a_halting_loss([_f1a_pi(x) for x in xs[1:]], w, b, tgt, beta, lam0)[0]


def _f1a_pre_adjoint(x0, W1, W2, w, b, tgt, beta, lam0, P):
    """S1 pre-norm reverse sweep (NOT the post-norm recursion):
    xbar_P = DPi(x_P) g_P;   xbar_l = xbar_{l+1} + DPi(x_l) [J_l^T xbar_{l+1} + g_l];  thetabar += (df/dtheta)^T xbar_{l+1}."""
    xs = _f1a_pre_forward(x0, W1, W2, P)
    us = [_f1a_pi(x) for x in xs]
    L, _, g, abar = _f1a_direct_cotangents(us[1:], w, b, tgt, beta, lam0)
    W1b, W2b = np.zeros_like(W1), np.zeros_like(W2)
    xbar = _f1a_dpi_apply(xs[P], g[P - 1])
    for l in range(P - 1, -1, -1):
        h = np.tanh(W1 @ us[l])
        W2b += np.outer(xbar, h)
        v = (1 - h * h) * (W2.T @ xbar)
        W1b += np.outer(v, us[l])
        ubar_l = W1.T @ v
        if l >= 1:
            ubar_l = ubar_l + g[l - 1]
        xbar = xbar + _f1a_dpi_apply(xs[l], ubar_l)
    wb = sum(abar[l] * us[l + 1] for l in range(P - 1))
    return L, dict(z0=xbar, W1=W1b, W2=W2b, w=wb, b=np.array(sum(abar)))


def _f1a_grad_check(lossfun, adjfun, z0, W1, W2, w, b, tgt, beta, lam0, P):
    """max |adjoint - FD6| and max |adjoint - complex-step| over ALL inputs (state, W1, W2, gate w, gate b)."""
    L, G = adjfun(z0, W1, W2, w, b, tgt, beta, lam0, P)
    args = dict(z0=z0.copy(), W1=W1.copy(), W2=W2.copy(), w=w.copy(), b=np.array(float(b)))
    worst_fd = worst_cs = 0.0
    for key, base in args.items():
        gk = np.asarray(G[key], dtype=float).reshape(base.shape)
        for idx in np.ndindex(base.shape if base.shape else (1,)):
            idx = idx if base.shape else ()

            def ev(delta, key=key, idx=idx):
                a2 = {k: (v.astype(complex) if np.iscomplexobj(delta) else v.copy()) for k, v in args.items()}
                a2[key][idx] = a2[key][idx] + delta
                return lossfun(a2["z0"], a2["W1"], a2["W2"], a2["w"], a2["b"], tgt, beta, lam0, P)

            worst_fd = max(worst_fd, abs(_f1a_fd6(ev, 4e-4) - gk[idx]))  # truncation O(h^6), rounding ~ eps |L|/h
            worst_cs = max(worst_cs, abs(np.imag(ev(1e-30j)) / 1e-30 - gk[idx]))
    return L, worst_fd, worst_cs


# ---- soft Snell envelope ---------------------------------------------------------------------------------------


def _f1a_soft_snell(ell, beta, log_lam0, log_1m_lam0):
    """Backward recursion W_P = ell_P, W_l = -beta log(lam0 e^{-ell_l/beta} + (1-lam0) e^{-W_{l+1}/beta}) in log space.
    Returns W (len P), optimal hazard logits a*_l (len P-1), optimal halting law q* (len P)."""
    ell_in = np.asarray(ell, dtype=float)
    shift = ell_in.min()  # W(ell + k) = W(ell) + k and q* is shift invariant: recentre to avoid cancellation at |ell|/beta >> 1
    ell = ell_in - shift
    P = ell.size
    W = np.empty(P)
    W[-1] = ell[-1]
    for l in range(P - 2, -1, -1):
        W[l] = -beta * np.logaddexp(log_lam0 - ell[l] / beta, log_1m_lam0 - W[l + 1] / beta)
    logits = (log_lam0 - log_1m_lam0) + (W[1:] - ell[:-1]) / beta
    logp0 = np.append(log_lam0 + log_1m_lam0 * np.arange(P - 1), log_1m_lam0 * (P - 1))
    q = np.exp(logp0 - ell / beta + W[0] / beta)
    return W + shift, logits, q


def _f1a_q_from_logits(a):
    lam = np.append(_f1a_sigmoid(np.asarray(a, dtype=float)), 1.0)
    S = np.concatenate([[1.0], np.cumprod(1 - lam[:-1])])
    return lam * S


def _f1a_L_of_logits(a, ell, beta, lam0):
    P = len(ell)
    q = _f1a_q_from_logits(a)
    p0 = np.append(lam0 * (1 - lam0) ** np.arange(P - 1), (1 - lam0) ** (P - 1))
    return float(np.sum(q * ell + beta * q * np.log(q / p0)))


def _f1a_gain(kappa, m, P1, P2):
    """Exact pre-norm extrapolation gain  prod_{l=P1}^{P2-1} (kappa + l + m)/(kappa + l + 1),  kappa = rho0/c, m = mu/c."""
    g = Fraction(1)
    for l in range(P1, P2):
        g *= (Fraction(kappa) + l + Fraction(m)) / (Fraction(kappa) + l + 1)
    return g


def _f1a_gamma_gain(rho0, mu, c, P1, P2):
    a = np.asarray((rho0 + mu) / c, dtype=complex)  # complex loggamma: scipy returns nan on the negative real axis
    b = np.asarray((rho0 + c) / c, dtype=complex)
    return np.exp(loggamma(a + P2) - loggamma(a + P1) - loggamma(b + P2) + loggamma(b + P1))


# ---- low-mantissa rounding ---------------------------------------------------------------------------------------


def _f1a_rn_bits(x, p):
    """Round-to-nearest-even to p significant bits (no exponent range limit)."""
    m, e = np.frexp(np.asarray(x, dtype=float))
    return np.ldexp(np.rint(np.ldexp(m, p)), e - p)


def _f1a_rn187(x):
    """Bit-exact (1,8,7) round-to-nearest-even (same bit trick as verify/float_formats.rn_1_8_7), as float64."""
    x32 = np.asarray(x, dtype=np.float32)
    bits = x32.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    return ((bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)).view(np.float32).astype(np.float64)


# ---- complexity model ------------------------------------------------------------------------------------------


def _f1a_cost(N, r):
    """Exact leading-constant operation counts (1 flop = one of + - * / sqrt compare; tanh counted separately)."""
    return dict(
        fwd_flops=4 * N * r + 3 * N - r + 1,  # one post-norm OR pre-norm step
        fwd_tanh=r,
        adj_state_flops=4 * N * r + 5 * N + 2 * r,  # cotangent of the state only
        adj_full_flops=8 * N * r + 5 * N + 2 * r,  # + rank-one accumulation of W1bar, W2bar
        jvp_iter_flops=4 * N * r + 7 * N + 2,  # one normalised power-iteration step with M
        gate_flops=2 * N + 1,  # <w,u> + b and threshold compare (eval-time rule a >= 0)
    )


def _f1a_halting_cost(q, c_block, c_gate):
    """Expected cost when the stop depth is distributed as q on {1..P}: l blocks and min(l, P-1) gates."""
    P = len(q)
    l = np.arange(1, P + 1)
    return float(np.sum(np.asarray(q) * (l * c_block + np.minimum(l, P - 1) * c_gate)))


def _f1a_complexity_table(sizes=(1024, 2048, 4096, 8192, 16384, 32768), r_of=lambda N: N // 4, k=20, shards=4,
                          P_train=3, P_eval=8):
    """Complexity / crossover model as a dict keyed by N (float64 state; flop convention of _f1a_cost)."""
    # reference halting law: soft-Snell optimum for ell_l = V0 gamma^l (Lyapunov decrease), horizon P_eval
    gam, V0, beta, lam0 = 0.6, 2.0, 0.2, 0.3
    _, _, qref = _f1a_soft_snell(V0 * gam ** np.arange(1, P_eval + 1), beta, np.log(lam0), np.log1p(-lam0))
    exp_depth = float(np.sum(np.arange(1, P_eval + 1) * qref))
    table = {}
    for N in sizes:
        r = r_of(N)
        c = _f1a_cost(N, r)
        fixed = P_eval * c["fwd_flops"]
        halt = _f1a_halting_cost(qref, c["fwd_flops"], c["gate_flops"])
        g = c["gate_flops"] / c["fwd_flops"]
        table[N] = dict(
            r=r,
            **c,
            cert_flops=k * c["jvp_iter_flops"] + 10 * N,  # k power steps + 5 inner products for the AR(2) finish
            cert_k=k,
            fwd_workspace_bytes=8 * (N + r),  # in-place: state + hidden
            tape_bytes_per_step=8 * (N + r + 1),  # u_l, h_l, sqrt(d)/|y_l|
            tape_bytes_train=8 * (N + r + 1) * P_train,
            adj_workspace_bytes=8 * (N + r),
            cert_workspace_bytes=8 * (3 * N + r) + 8 * (N + r),  # 3 Krylov vectors + temp, cached u*, D
            param_bytes=16 * N * r,
            tape_bytes_per_step_fp187=2 * (N + r) + 8,
            wire_scalars_fwd_step=2 * shards * (r + 1),
            wire_scalars_adj_step=2 * shards * (r + 1),
            wire_scalars_gate=shards + 1,
            shards=shards,
            gate_overhead_ratio=g,
            breakeven_depth_fraction=1.0 / (1.0 + g),  # halting wins iff E[depth]/P_eval is below this (gate at every depth)
            fixed_depth_flops=fixed,
            halting_expected_flops=halt,
            guarded_flops=min(fixed, halt),  # guard: fall back to fixed depth if the gate does not pay
            use_gate=bool(halt < fixed),
            expected_depth=exp_depth,
            halting_saving_fraction=1.0 - min(fixed, halt) / fixed,
        )
    return table


class _F1aCounter:
    def __init__(self):
        self.flops = 0
        self.tanh = 0


def _f1a_counted_dot(a, b, cnt):
    s = a[0] * b[0]
    cnt.flops += 1
    for i in range(1, len(a)):
        s = s + a[i] * b[i]
        cnt.flops += 2
    return s


def _f1a_counted_forward(u, W1, W2, cnt):
    """Scalar-loop post-norm step with an operation counter (reference for the closed-form counts)."""
    N, r = len(u), W1.shape[0]
    h = np.empty(r)
    for i in range(r):
        h[i] = np.tanh(_f1a_counted_dot(W1[i], u, cnt))
        cnt.tanh += 1
    y = np.empty(N)
    for j in range(N):
        y[j] = u[j] + _f1a_counted_dot(W2[j], h, cnt)
        cnt.flops += 1
    n2 = _f1a_counted_dot(y, y, cnt)
    s = np.sqrt(N) / np.sqrt(n2)
    cnt.flops += 2  # sqrt, divide (sqrt(N) is a precomputed constant)
    out = np.empty(N)
    for j in range(N):
        out[j] = s * y[j]
        cnt.flops += 1
    return out, h, s


def _f1a_counted_adjoint(ubar, u_next, u_prev, h, s, W1, W2, cnt, params=True):
    N, r = len(ubar), W1.shape[0]
    sig = _f1a_counted_dot(u_next, ubar, cnt) / N
    cnt.flops += 1
    g = np.empty(N)
    for j in range(N):
        g[j] = s * (ubar[j] - sig * u_next[j])
        cnt.flops += 3
    v = np.empty(r)
    for i in range(r):
        v[i] = (1.0 - h[i] * h[i]) * _f1a_counted_dot(W2[:, i], g, cnt)
        cnt.flops += 3
    out = np.empty(N)
    for j in range(N):
        out[j] = g[j] + _f1a_counted_dot(W1[:, j], v, cnt)
        cnt.flops += 1
    W1b = W2b = None
    if params:
        W2b = np.outer(g, h)
        W1b = np.outer(v, u_prev)
        cnt.flops += 4 * N * r  # multiply + accumulate for each of the 2 N r parameter cotangents
    return out, W1b, W2b


def _f1a_counted_jvp_iter(v, ustar, Dh, c, W1, W2, cnt):
    N, r = len(v), W1.shape[0]
    t = np.empty(r)
    for i in range(r):
        t[i] = Dh[i] * _f1a_counted_dot(W1[i], v, cnt)
        cnt.flops += 1
    wv = np.empty(N)
    for j in range(N):
        wv[j] = v[j] + _f1a_counted_dot(W2[j], t, cnt)
        cnt.flops += 1
    sig = _f1a_counted_dot(ustar, wv, cnt) / N
    cnt.flops += 1
    for j in range(N):
        wv[j] = wv[j] - sig * ustar[j]
        cnt.flops += 2
    nrm = np.sqrt(_f1a_counted_dot(wv, wv, cnt))
    cnt.flops += 1
    growth = nrm / (1.0 + c)  # |M v| for unit v
    inv = 1.0 / nrm
    cnt.flops += 2
    for j in range(N):
        wv[j] = wv[j] * inv
        cnt.flops += 1
    return wv, growth


# --------------------------------------------------------------------------------------------------------------
# S1  forward derivative and exact reverse-mode adjoints
# --------------------------------------------------------------------------------------------------------------


def test_f1a_s1_dpi_symbolic():
    d = 3
    y = sp.Matrix(sp.symbols("y0:3", real=True))
    n = sp.sqrt(sum(yi**2 for yi in y))
    jac = (sp.sqrt(d) * y / n).jacobian(y)
    yh = y / n
    claim = sp.sqrt(d) / n * (sp.eye(d) - yh * yh.T)
    assert (jac - claim).applyfunc(sp.simplify) == sp.zeros(d, d)
    assert claim == claim.T  # symmetric => DPi is its own adjoint
    assert (claim * y).applyfunc(sp.simplify) == sp.zeros(d, 1)  # radial directions are annihilated


def test_f1a_s1_postnorm_adjoint_fd_and_complex_step():
    rng = np.random.default_rng(20261203)
    d, r, P = 7, 5, 4
    W1 = rng.normal(size=(r, d)) / np.sqrt(d)
    W2 = rng.normal(size=(d, r)) * 0.7
    w, b, tgt = rng.normal(size=d) * 0.4, -0.3, _f1a_pi(rng.normal(size=d))
    u0 = _f1a_pi(rng.normal(size=d))
    L, e_fd, e_cs = _f1a_grad_check(_f1a_post_loss, _f1a_post_adjoint, u0, W1, W2, w, b, tgt, 0.37, 0.3, P)
    assert e_fd < 1e-9 and e_cs < 1e-13, (e_fd, e_cs)
    # terminal-only loss ell(u_P): the pure recursion ubar_l = (I + J_l)^T DPi(y_l) ubar_{l+1}
    us, ys = _f1a_post_forward(u0, W1, W2, P)
    ubar = us[-1] - tgt
    for l in range(P - 1, -1, -1):
        ybar = _f1a_dpi_apply(ys[l], ubar)
        h = np.tanh(W1 @ us[l])
        ubar = ybar + W1.T @ ((1 - h * h) * (W2.T @ ybar))
    term = lambda z: 0.5 * np.sum((_f1a_post_forward(z, W1, W2, P)[0][-1] - tgt) ** 2)
    cs = np.array([np.imag(term(u0 + 1e-30j * np.eye(d)[i])) / 1e-30 for i in range(d)])
    assert np.max(np.abs(cs - ubar)) < 1e-13


def test_f1a_s1_prenorm_adjoint_fd_and_complex_step():
    rng = np.random.default_rng(42)
    d, r, P = 7, 5, 4
    W1 = rng.normal(size=(r, d)) / np.sqrt(d)
    W2 = rng.normal(size=(d, r)) * 0.7
    w, b, tgt = rng.normal(size=d) * 0.4, 0.2, _f1a_pi(rng.normal(size=d))
    x0 = 1.7 * _f1a_pi(rng.normal(size=d))
    L, e_fd, e_cs = _f1a_grad_check(_f1a_pre_loss, _f1a_pre_adjoint, x0, W1, W2, w, b, tgt, 0.37, 0.3, P)
    assert e_fd < 1e-9 and e_cs < 1e-13, (e_fd, e_cs)
    # CORRECTION to "same for pre-norm": applying the post-norm propagator (I+J)^T DPi to the pre-norm model is wrong.
    xs = _f1a_pre_forward(x0, W1, W2, P)
    _, G = _f1a_pre_adjoint(x0, W1, W2, w, b, tgt, 0.37, 0.3, P)
    us = [_f1a_pi(x) for x in xs]
    _, _, g, _ = _f1a_direct_cotangents(us[1:], w, b, tgt, 0.37, 0.3)
    wrong = g[P - 1].copy()
    for l in range(P - 1, -1, -1):
        ybar = _f1a_dpi_apply(xs[l], wrong)
        h = np.tanh(W1 @ us[l])
        wrong = ybar + W1.T @ ((1 - h * h) * (W2.T @ ybar))
    assert np.linalg.norm(wrong - G["z0"]) > 1e-2 * np.linalg.norm(G["z0"])
    # the pre-norm map is NOT scale invariant in x_0 (the radius rho_0 is a state variable): <x0, xbar0> != 0 ...
    assert abs(np.dot(x0, G["z0"])) > 1e-3
    # ... whereas every cotangent pulled back through a read Pi(x_l) is tangential: <x_P, DPi(x_P) g> = 0
    assert abs(np.dot(xs[P], _f1a_dpi_apply(xs[P], g[P - 1]))) < 1e-12


def test_f1a_s1_adjoint_spectrum_duality():
    """The reverse sweep carries the same spectral objects as the forward stability theory (S2/S3):
    post-norm at a fixed point   ubar_0 = (A^T)^P g,           A = P_perp (I + J)/(1 + c)   (geometric in P)
    pre-norm on the invariant ray xbar_0 = B G_P^T B^T g / rho_0, G_P = prod (rho_l I + J_T)/(rho_l + c) (power law in P)."""
    d, r, c = 8, 6, 1.0
    ustar, W1, W2 = _f1a_planted(d, r, c, 1.2, 2)
    B = _f1a_tbasis(ustar)
    J = _f1a_jac(ustar, W1, W2)
    JT = B.T @ J @ B
    tgt = _f1a_pi(np.random.default_rng(8).normal(size=d))
    g = ustar - tgt
    A = (np.eye(d) - np.outer(ustar, ustar) / d) @ (np.eye(d) + J) / (1 + c)
    for P in (1, 3, 8):
        # post-norm, terminal loss, trajectory u_l = u*
        us, ys = _f1a_post_forward(ustar, W1, W2, P)
        ubar = us[-1] - tgt
        for l in range(P - 1, -1, -1):
            ybar = _f1a_dpi_apply(ys[l], ubar)
            assert abs(ys[l] @ ybar) < 1e-12  # cotangent of the pre-normalisation state is exactly tangential
            h = np.tanh(W1 @ us[l])
            ubar = ybar + W1.T @ ((1 - h * h) * (W2.T @ ybar))
        assert np.max(np.abs(ubar - np.linalg.matrix_power(A.T, P) @ g)) < 1e-12
        # pre-norm, terminal loss, trajectory x_l = (rho_0 + l c) u*
        for rho0 in (0.5, 2.0):
            xs = _f1a_pre_forward(rho0 * ustar, W1, W2, P)
            assert np.linalg.norm(xs[-1] - (rho0 + P * c) * ustar) < 1e-12
            xbar = _f1a_dpi_apply(xs[P], _f1a_pi(xs[P]) - tgt)
            for l in range(P - 1, -1, -1):
                h = np.tanh(W1 @ _f1a_pi(xs[l]))
                nxt = xbar + _f1a_dpi_apply(xs[l], W1.T @ ((1 - h * h) * (W2.T @ xbar)))
                assert abs(xs[l] @ nxt - xs[l] @ xbar) < 1e-12  # radial cotangent is transported unchanged
                xbar = nxt
            G = np.eye(d - 1)
            for l in range(P):
                G = ((rho0 + l * c) * np.eye(d - 1) + JT) / (rho0 + l * c + c) @ G
            assert np.max(np.abs(xbar - B @ (G.T @ (B.T @ g)) / rho0)) < 1e-12
            assert abs(ustar @ xbar) < 1e-12  # on the ray the loss does not depend on rho_0


@_f1a_mp80
def test_f1a_s1_adjoint_mpmath80():
    dm, rm, Pm = 4, 3, 3
    rng = np.random.default_rng(7)
    W1 = mp.matrix((rng.normal(size=(rm, dm)) / 2).tolist())
    W2 = mp.matrix((rng.normal(size=(dm, rm)) * 0.7).tolist())
    mpi = lambda y: y * (mp.sqrt(len(y)) / mp.sqrt(sum(yi * yi for yi in y)))
    u0 = mpi(mp.matrix(rng.normal(size=dm).tolist()))
    tm = mpi(mp.matrix(rng.normal(size=dm).tolist()))

    def fwd(u0_, W1_, W2_):
        us, ys = [u0_], []
        for _ in range(Pm):
            y = us[-1] + W2_ * mp.matrix([mp.tanh(t) for t in W1_ * us[-1]])
            ys.append(y)
            us.append(mpi(y))
        e = us[-1] - tm
        return sum(ei * ei for ei in e) / 2, us, ys

    _, us, ys = fwd(u0, W1, W2)
    ubar = us[-1] - tm
    W1b, W2b = mp.zeros(rm, dm), mp.zeros(dm, rm)
    for l in range(Pm - 1, -1, -1):
        y = ys[l]
        n = mp.sqrt(sum(yi * yi for yi in y))
        yh = y / n
        ybar = (ubar - yh * (yh.T * ubar)[0]) * (mp.sqrt(dm) / n)
        h = mp.matrix([mp.tanh(t) for t in W1 * us[l]])
        W2b += ybar * h.T
        p = W2.T * ybar
        v = mp.matrix([(1 - h[i] ** 2) * p[i] for i in range(rm)])
        W1b += v * us[l].T
        ubar = ybar + W1.T * v
    hh = mp.mpf(10) ** (-25)
    worst = mp.mpf(0)
    for i in range(dm):
        e = mp.zeros(dm, 1)
        e[i] = hh
        worst = max(worst, abs((fwd(u0 + e, W1, W2)[0] - fwd(u0 - e, W1, W2)[0]) / (2 * hh) - ubar[i]))
    for i in range(rm):
        for j in range(dm):
            E = mp.zeros(rm, dm)
            E[i, j] = hh
            worst = max(worst, abs((fwd(u0, W1 + E, W2)[0] - fwd(u0, W1 - E, W2)[0]) / (2 * hh) - W1b[i, j]))
            worst = max(worst, abs((fwd(u0, W1, W2 + E.T)[0] - fwd(u0, W1, W2 - E.T)[0]) / (2 * hh) - W2b[j, i]))
    assert worst < mp.mpf(10) ** (-45), worst  # FD truncation ~ h^2 = 1e-50


# --------------------------------------------------------------------------------------------------------------
# S2  post-norm stability
# --------------------------------------------------------------------------------------------------------------


def test_f1a_s2_fixed_point_and_tangent_jacobian():
    d, r = 9, 7
    for c in (0.8, -0.4, 3.0, -2.6):  # c > -1: fixed point;  c < -1: antipodal image
        ustar, W1, W2 = _f1a_planted(d, r, c, 0.9, 3)
        phi = lambda u: _f1a_pi(u + _f1a_block(u, W1, W2))
        sgn = 1.0 if c > -1 else -1.0
        assert np.linalg.norm(phi(ustar) - sgn * ustar) < 1e-13
        J = _f1a_jac(ustar, W1, W2)
        Pp = np.eye(d) - np.outer(ustar, ustar) / d
        claim = Pp @ (np.eye(d) + J) / abs(1 + c)  # DPhi(u*) = P_perp (I + J)/|1 + c|
        num = np.column_stack([np.imag(phi(ustar + 1e-30j * np.eye(d)[i])) / 1e-30 for i in range(d)])
        assert np.max(np.abs(num - claim)) < 1e-13
        B = _f1a_tbasis(ustar)
        M = (np.eye(d - 1) + B.T @ J @ B) / (1 + c)
        ev_full = np.linalg.eigvals(sgn * claim)
        ev_M = np.linalg.eigvals(M)
        # nonzero spectrum of P_perp(I+J)/(1+c) on R^d equals spec(M); the extra eigenvalue is 0
        for z in ev_M:
            assert np.min(np.abs(ev_full - z)) < 1e-10
        assert np.min(np.abs(ev_full)) < 1e-12
        # stability criterion two ways: rho(M) < 1  <=>  |1 + mu| < |1 + c| for all mu in spec(J_T)
        mu = np.linalg.eigvals(B.T @ J @ B)
        assert (np.max(np.abs(ev_M)) < 1) == (np.max(np.abs(1 + mu)) < abs(1 + c))
    # converse direction: a fixed point forces F(u*) parallel to u* with c > -1 (checked on a converged iterate)
    ustar, W1, W2 = _f1a_planted(d, r, 0.8, 0.9, 3)
    W2p = W2 + 0.05 * np.random.default_rng(0).normal(size=W2.shape)
    u = ustar.copy()
    for _ in range(600):
        u = _f1a_pi(u + _f1a_block(u, W1, W2p))
    Fu = _f1a_block(u, W1, W2p)
    cfit = (u @ Fu) / d
    assert np.linalg.norm(Fu - cfit * u) < 1e-12 and cfit > -1


def test_f1a_s2_rates_match_rho_float64():
    rels = {}
    for d, r in ((6, 6), (12, 8)):
        for name, c, scale in (("stable", 0.8, 0.9), ("unstable", 0.1, 1.6)):
            ustar, W1, W2 = _f1a_planted(d, r, c, scale, 0)
            B = _f1a_tbasis(ustar)
            M = (np.eye(d - 1) + B.T @ _f1a_jac(ustar, W1, W2) @ B) / (1 + c)
            rho = np.max(np.abs(np.linalg.eigvals(M)))
            assert (rho < 1) == (name == "stable")
            v = np.random.default_rng(1).normal(size=d - 1)
            v /= np.linalg.norm(v)
            e0 = 1e-5 if rho < 1 else 1e-13
            u = _f1a_pi(ustar + e0 * (B @ v))
            E = []
            for _ in range(400):
                E.append(B.T @ (u - ustar))
                if np.linalg.norm(E[-1]) > 1e-2:
                    break
                u = _f1a_pi(u + _f1a_block(u, W1, W2))
            E = np.array(E)
            nrm = np.linalg.norm(E, axis=1)
            # first-order law e_k = M^k e_0 + O(|e_0|^2) over the first 3 and 8 steps
            if rho < 1:
                for k in (3, 8):
                    pred = np.linalg.matrix_power(M, k) @ E[0]
                    assert np.linalg.norm(E[k] - pred) < 50 * e0 * np.linalg.norm(pred)
            idx = np.where((nrm > 1e-11) & (nrm < 3e-6))[0]
            est = _f1a_ar_rate(E[idx[-1] - 15 : idx[-1] + 1], p=2)
            rels[(d, name)] = abs(est / rho - 1)
            assert rels[(d, name)] < 1e-3, (d, name, rho, est)  # >= 3 digits
            assert (nrm[-1] < nrm[0]) == (rho < 1)  # stable iff rho(M) < 1 on this hyperbolic example
    assert max(rels.values()) < 1e-4


@_f1a_mp80
def test_f1a_s2_rates_match_rho_mpmath80():
    d, r = 5, 4
    for c, scale, e0exp in ((0.8, 0.9, -12), (0.1, 1.6, -70)):
        ustar, W1, W2 = _f1a_planted(d, r, c, scale, 11)
        W1m, W20 = mp.matrix(W1.tolist()), mp.matrix(W2.tolist())
        us = mp.matrix(ustar.tolist())
        us = us * (mp.sqrt(d) / mp.norm(us))
        h = mp.matrix([mp.tanh(t) for t in W1m * us])
        W2m = W20 + (c * us - W20 * h) * h.T / (h.T * h)[0]

        def phi(u):
            y = u + W2m * mp.matrix([mp.tanh(t) for t in W1m * u])
            return y * (mp.sqrt(d) / mp.norm(y))

        assert mp.norm(phi(us) - us) < mp.mpf(10) ** (-75)
        Jm = W2m * mp.diag([1 - hi**2 for hi in h]) * W1m
        A = (mp.eye(d) - us * us.T / d) * (mp.eye(d) + Jm) / (1 + c)
        rho = max(abs(e) for e in mp.eig(A, left=False, right=False))
        rng = np.random.default_rng(5)
        v = mp.matrix(rng.normal(size=d).tolist())
        v = v - us * ((us.T * v)[0] / d)
        u = us + mp.mpf(10) ** e0exp * v
        u = u * (mp.sqrt(d) / mp.norm(u))
        probe = mp.matrix(rng.normal(size=d).tolist())
        s = []
        for _ in range(150):
            s.append((probe.T * (u - us))[0])
            u = phi(u)
        s0, s1, s2, s3 = s[-4:]  # 2-pole Prony fit on the scalar sequence
        det = s1 * s1 - s2 * s0
        a = (s2 * s1 - s3 * s0) / det
        b = (s3 * s1 - s2 * s2) / det
        est = max(abs(z) for z in mp.polyroots([1, -a, -b]))
        assert (rho < 1) == (c == 0.8)
        assert abs(est / rho - 1) < mp.mpf(10) ** (-12), (rho, est)


def test_f1a_s2_radial_gain_rate_exact():
    # J_T = 0: F(u) = c u* <u*,u>/d  =>  tan(angle) contracts by exactly 1/(1+c) per step (any c > -1, any angle)
    d = 6
    rng = np.random.default_rng(0)
    ustar = _f1a_pi(rng.normal(size=d))
    for c in (0.5, 3.0, -0.5):
        u = _f1a_pi(ustar + 0.3 * rng.normal(size=d))
        tans = []
        for _ in range(6):
            par = (u @ ustar) / d
            tans.append(np.linalg.norm(u - par * ustar) / np.sqrt(d) / par)
            u = _f1a_pi(u + c * ustar * (ustar @ u) / d)
        ratios = np.array(tans[1:]) / np.array(tans[:-1])
        assert np.max(np.abs(ratios * (1 + c) - 1)) < 1e-11
    # radial gain enlarges the disk |1 + mu| < 1 + c: the same J_T is unstable at c = 0 and stable at c = 1
    K = _f1a_blockdiag(_f1a_cpair(0.3, 0.9), np.array([[-0.2]]), np.array([[0.4]]), np.array([[-1.1]]))
    mu = np.linalg.eigvals(K)
    assert np.max(np.abs(1 + mu)) > 1.0 and np.max(np.abs(1 + mu)) < 2.0
    finals = {}
    for c in (0.0, 1.0):
        ustar, B, f = _f1a_ctrl_block(6, K, c, 0.3, 0.2, 1)
        u = _f1a_pi(ustar + 1e-6 * (B @ np.ones(5)))
        for _ in range(60):
            u = _f1a_pi(u + f(u))
        finals[c] = np.linalg.norm(u - ustar)
    assert finals[0.0] > 1e-3 and finals[1.0] < 1e-9


def test_f1a_s2_nonnormal_transient_refutes_rho_power_law():
    # F(u) = A u (normalised power iteration).  rho(M) = 1/2 yet the worst-case extrapolation gain from P_train = 3
    # to P_eval in {4, 6, 8} is ||M^k||_2 = 10.02, 7.50, 3.13 (k = 1, 3, 5), not rho^k = 0.5, 0.125, 0.031.
    c, Kc = 1.0, 20.0
    Bm = np.array([[1 + c, 0, 0], [0, 1, Kc], [0, 0, 1.0]])
    M = Bm[1:, 1:] / (1 + c)
    assert abs(np.max(np.abs(np.linalg.eigvals(M))) - 0.5) < 1e-12
    ustar = np.sqrt(3) * np.eye(3)[0]
    shear_norm = lambda a: (a + np.sqrt(a * a + 4.0)) / 2.0  # exact: ||[[1, a],[0, 1]]||_2
    expect = {k: 0.5**k * shear_norm(k * Kc) for k in (1, 3, 5)}  # 10.0249..., 7.5021..., 3.1253...
    for k in (1, 3, 5):
        Mk = np.linalg.matrix_power(M, k)
        _, s, Vt = np.linalg.svd(Mk)
        assert abs(s[0] - 0.5**k * np.linalg.norm(np.array([[1, k * Kc], [0, 1.0]]), 2)) < 1e-12
        assert abs(s[0] - expect[k]) < 1e-12 and abs(expect[k] - {1: 10.0249, 3: 7.5021, 5: 3.1253}[k]) < 1e-4
        e = np.zeros(3)
        e[1:] = 1e-7 * Vt[0]
        u = _f1a_pi(ustar + e)
        e0 = np.linalg.norm(u - ustar)
        for _ in range(k):
            u = _f1a_pi(u + (Bm - np.eye(3)) @ u)
        gain = np.linalg.norm(u - ustar) / e0
        assert abs(gain / s[0] - 1) < 1e-5
        assert gain > 1.0 and gain > 20 * 0.5**k  # error GROWS although rho(M) < 1
        # the gnomonic chart t = (u_2/u_1, u_3/u_1) linearises power iteration exactly: t_k = M^k t_0, any amplitude
        u = _f1a_pi(np.array([1.0, 0.7, -0.4]))
        t0 = u[1:] / u[0]
        for _ in range(k):
            u = _f1a_pi(u + (Bm - np.eye(3)) @ u)
        assert np.max(np.abs(u[1:] / u[0] - Mk @ t0)) < 1e-12
    # asymptotically the rho-law is recovered: ||M^k||^(1/k) -> rho
    assert abs(np.linalg.norm(np.linalg.matrix_power(M, 400), 2) ** (1 / 400) - 0.5) < 0.012


def test_f1a_s2_boundary_and_antipodal_cases():
    # boundary rho(M) = 1: F(u) = a(u) R u, a = -/+ (u_2/sqrt 2)^3.  Same linearisation (J = 0, c = 0, M = 1), opposite fate.
    R = np.array([[0, -1.0], [1, 0]])
    res = {}
    for sgn in (-1, +1):
        u = np.sqrt(2) * np.array([np.cos(0.1), np.sin(0.1)])
        for l in range(2000):
            if abs(np.arctan2(u[1], u[0])) > 1.0:
                break
            u = _f1a_pi(u + sgn * (u[1] / np.sqrt(2)) ** 3 * (R @ u))
        res[sgn] = (abs(np.arctan2(u[1], u[0])), l)
    assert res[+1][0] > 1.0 and res[+1][1] < 100  # unstable
    th = res[-1][0]  # stable but only algebraically: theta_l ~ (2 l + theta_0^-2)^(-1/2)
    assert abs(th / (1 / np.sqrt(2 * 2000 + 100)) - 1) < 5e-3
    # c < -1 with odd F: u* -> -u* -> u* (2-cycle); per-step rate rho(M) with M = (I + J_T)/(1 + c)
    d, r, c = 10, 7, -2.6
    ustar, W1, W2 = _f1a_planted(d, r, c, 0.9, 4)
    phi = lambda u: _f1a_pi(u + _f1a_block(u, W1, W2))
    assert np.linalg.norm(phi(ustar) + ustar) < 1e-13 and np.linalg.norm(phi(phi(ustar)) - ustar) < 1e-13
    B = _f1a_tbasis(ustar)
    M = (np.eye(d - 1) + B.T @ _f1a_jac(ustar, W1, W2) @ B) / (1 + c)
    v = np.random.default_rng(1).normal(size=d - 1)
    u = _f1a_pi(ustar + 1e-6 * (B @ v))
    e0 = B.T @ (u - ustar)
    for k in range(1, 7):
        u = phi(u)
        pred = np.linalg.matrix_power(M, k) @ e0  # in the frame of (-1)^k u*: e_k = M^k e_0
        ek = B.T @ ((-1) ** k * u - ustar)
        assert np.linalg.norm(ek - pred) < 1e-4 * np.linalg.norm(pred)


# --------------------------------------------------------------------------------------------------------------
# S3  pre-norm stability (algebraic)
# --------------------------------------------------------------------------------------------------------------


@_f1a_mp80
def test_f1a_s3_gamma_product_formula():
    a, b = sp.symbols("a b")
    for P in (1, 2, 3, 5, 8):
        prod = sp.Mul(*[(a + l) / (b + l) for l in range(P)])
        gam = sp.gamma(a + P) * sp.gamma(b) / (sp.gamma(a) * sp.gamma(b + P))
        assert sp.simplify(sp.gammasimp(gam) - prod) == 0
    worst = mp.mpf(0)
    cases = ((1, mp.mpc("0.3", "2.0"), mp.mpf("0.7")), (mp.mpf("2.5"), mp.mpf(-3), mp.mpf("0.4")),
             (1, mp.mpc("-0.2", "-5"), mp.mpf(2)), (mp.mpf("0.1"), mp.mpf("1.9"), mp.mpf(1)))
    for r0, mu, c in cases:
        for P in (1, 3, 4, 6, 8, 60):
            prod = mp.mpf(1)
            for l in range(P):
                prod *= (r0 + l * c + mu) / (r0 + l * c + c)
            aa, bb = (r0 + mu) / c, (r0 + c) / c
            g = mp.gamma(aa + P) * mp.gamma(bb) / (mp.gamma(aa) * mp.gamma(bb + P))
            worst = max(worst, abs(g / prod - 1))
            g64 = _f1a_gamma_gain(float(r0), complex(mu), float(c), 0, P)  # binary64 loggamma evaluation
            assert abs(g64 / complex(prod) - 1) < 1e-12
    assert worst < mp.mpf(10) ** (-70)
    # asymptotics |G_P| ~ |Gamma(b)/Gamma(a)| P^(Re mu/c - 1)
    r0, mu, c = mp.mpf(1), mp.mpc("0.3", "2.0"), mp.mpf("0.7")
    aa, bb = (r0 + mu) / c, (r0 + c) / c
    P = 10**7
    g = mp.exp(mp.loggamma(aa + P) + mp.loggamma(bb) - mp.loggamma(aa) - mp.loggamma(bb + P))
    asym = mp.gamma(bb) / mp.gamma(aa) * mp.mpf(P) ** (aa - bb)
    assert abs(g / asym - 1) < mp.mpf("1e-6")
    assert abs(mp.re(aa - bb) - (mp.mpf("0.3") / c - 1)) < mp.mpf(10) ** (-70)


def test_f1a_s3_projected_euler_identity_and_first_order_law():
    d, r = 8, 6
    ustar, W1, W2 = _f1a_planted(d, r, 1.0, 1.2, 2)
    B = _f1a_tbasis(ustar)
    JT = B.T @ _f1a_jac(ustar, W1, W2) @ B
    # J_T does not depend on the planted radial gain c
    assert np.max(np.abs(JT - B.T @ _f1a_jac(*_f1a_planted(d, r, 2.7, 1.2, 2)) @ B)) < 1e-12
    # exact identity: u' = Pi(u + f_T/(rho + alpha)), rho' = sqrt((rho + alpha)^2 + |f_T|^2/d)
    x = 1.3 * _f1a_pi(np.random.default_rng(0).normal(size=d))
    for _ in range(8):
        u = _f1a_pi(x)
        rho = np.linalg.norm(x) / np.sqrt(d)
        fu = _f1a_block(u, W1, W2)
        al = u @ fu / d
        fT = fu - al * u
        xn = x + fu
        assert np.linalg.norm(_f1a_pi(xn) - _f1a_pi(u + fT / (rho + al))) < 1e-13
        assert abs(np.linalg.norm(xn) / np.sqrt(d) - np.sqrt((rho + al) ** 2 + fT @ fT / d)) < 1e-13
        x = xn
    # first-order law delta_P = prod_l (rho_l I + J_T)/(rho_l + c) delta_0 with an O(|delta_0|^2) remainder
    v = np.random.default_rng(3).normal(size=d - 1)
    v /= np.linalg.norm(v)
    c, rho0 = 1.0, 1.0
    for P in (3, 4, 6, 8):
        G = np.eye(d - 1)
        for l in range(P):
            G = ((rho0 + l * c) * np.eye(d - 1) + JT) / (rho0 + l * c + c) @ G
        disc = []
        for eps in (1e-2, 1e-3, 1e-4):
            x = rho0 * _f1a_pi(ustar + eps * (B @ v))
            for _ in range(P):
                x = x + _f1a_block(_f1a_pi(x), W1, W2)
            disc.append(np.linalg.norm(B.T @ _f1a_pi(x) - eps * (G @ v)) / eps**2)
        assert max(disc) < 1.0 and abs(disc[0] / disc[2] - 1) < 0.05  # remainder = K eps^2 with a stable K


def test_f1a_s3_power_law_dichotomy_and_matrix_gamma_law():
    d = 6
    S = np.eye(5) + 0.3 * np.random.default_rng(0).normal(size=(5, 5))
    K = S @ _f1a_blockdiag(_f1a_cpair(0.2, 1.5), np.array([[0.6]]), np.array([[-0.4]]), np.array([[0.1]])) @ np.linalg.inv(S)
    mus, V = np.linalg.eig(K)
    v = np.random.default_rng(3).normal(size=5)
    v /= np.linalg.norm(v)
    growth = {}
    for c in (1.0, 0.45):  # max Re mu = 0.6: c = 1 converges (exponent -0.4), c = 0.45 diverges (exponent +1/3)
        ustar, B, f = _f1a_ctrl_block(d, K, c, 0.3, 0.2, 1)
        x = _f1a_pi(ustar + 1e-7 * (B @ v))
        rec = {}
        for l in range(4001):
            if l in (0, 3, 8, 500, 1000, 2000, 4000):
                rec[l] = B.T @ _f1a_pi(x)
            x = x + f(_f1a_pi(x))
        for P in (3, 8, 500, 4000):
            g = _f1a_gamma_gain(1.0, mus, c, 0, P)
            pred = (V @ np.diag(g) @ np.linalg.inv(V)).real @ rec[0]
            assert np.linalg.norm(rec[P] - pred) < 1e-4 * np.linalg.norm(pred)
        slope = np.log(np.linalg.norm(rec[4000]) / np.linalg.norm(rec[1000])) / np.log(4.0)
        growth[c] = slope
        assert abs(slope - (0.6 / c - 1)) < 0.03, (c, slope)  # power law P^(Re mu_max / c - 1)
    assert growth[1.0] < 0 < growth[0.45]
    # half-plane, not disk: mu = -0.5 + 40i violates every post-norm-style disk |rho_l + mu| < rho_l + c for the first
    # ~ 500 steps (transient growth), yet Re mu < c => the Gamma product still tends to 0
    mu, c = -0.5 + 40j, 1.0
    mods = [abs(_f1a_gamma_gain(1.0, mu, c, 0, P)) for P in (3, 8, 100, 10**4, 10**6, 10**8)]
    assert mods[1] > mods[0] > 1.0 and mods[2] > 100 and mods[-1] < mods[-2] < mods[-3]
    assert abs((1.0 + 0 * c) + mu) > 1.0 + c  # first-step multiplier has modulus > 1
    lstar = (abs(mu) ** 2 - c**2) / (2 * (c - mu.real))  # multiplier modulus < 1 iff rho_l > l*
    for rho in (0.5 * lstar, 2 * lstar):
        assert (abs(rho + mu) < rho + c) == (rho > lstar)
    # finite-depth refinement: step l contracts the mode iff mu lies in the disk D_l = {|rho_l + mu| < rho_l + c}; the disks
    # are nested (internally tangent at mu = c) and exhaust the half-plane.  spec(J_T) in D_{P_train} is therefore
    # sufficient for a monotonically decreasing modal gain at EVERY later depth.
    rng = np.random.default_rng(21)
    c, rho0, Ptr = 1.0, 1.0, 3
    n_in = 0
    for _ in range(400):
        mu = complex(rng.uniform(-12, 1.5), rng.uniform(-8, 8))
        in_disk = [abs(rho0 + l * c + mu) < rho0 + l * c + c for l in range(0, 40)]
        assert all((not a) or b for a, b in zip(in_disk, in_disk[1:]))  # D_l subset D_{l+1}
        if mu.real < c:
            assert abs(rho0 + 10**7 * c + mu) < rho0 + 10**7 * c + c  # eventually inside (half-plane exhaustion)
        else:
            assert not any(in_disk)
        gains = [abs(complex(_f1a_gamma_gain(rho0, mu, c, Ptr, Pe))) for Pe in (4, 5, 6, 7, 8)]
        if in_disk[Ptr]:
            n_in += 1
            assert gains[0] < 1 and all(g2 < g1 for g1, g2 in zip(gains, gains[1:]))
        if not in_disk[7]:
            assert gains[0] >= 1 and all(g2 >= g1 for g1, g2 in zip(gains, gains[1:]))
    assert 50 < n_in < 350
    # marginal Re mu = c: modulus tends to the finite non-zero constant |Gamma(b)/Gamma(a)| (no decay, no growth)
    mu = 1.0 + 3.0j
    lim = abs(np.exp(loggamma(2.0) - loggamma((1 + mu) / 1.0)))
    assert abs(abs(_f1a_gamma_gain(1.0, mu, 1.0, 0, 10**7)) / lim - 1) < 1e-5
    # deadbeat: rho_0 + mu = -k c annihilates the mode after k + 1 steps
    assert _f1a_gain(1, -4, 0, 4) == 0 and _f1a_gain(1, -4, 0, 3) != 0


def test_f1a_s3_zero_and_negative_radial_gain():
    d = 6
    S = np.eye(5) + 0.3 * np.random.default_rng(0).normal(size=(5, 5))
    Si = np.linalg.inv(S)
    v = np.random.default_rng(5).normal(size=5)
    v /= np.linalg.norm(v)
    # c = 0: ray of fixed points, geometric multiplier I + J_T/rho_0; stable iff rho_0 > max |mu|^2/(2|Re mu|)
    K = S @ _f1a_blockdiag(_f1a_cpair(-0.5, 1.0), np.array([[-1.0]]), np.array([[-0.3]]), np.array([[-0.7]])) @ Si
    mus = np.linalg.eigvals(K)
    thr = np.max(np.abs(mus) ** 2 / (2 * -mus.real))
    assert abs(thr - 1.25) < 1e-9
    ustar, B, f = _f1a_ctrl_block(d, K, 0.0, 0.3, 0.2, 1)
    for rho0 in (1.0, 1.5, 2.0, 5.0):
        Mult = np.eye(5) + K / rho0
        pred_rho = np.max(np.abs(np.linalg.eigvals(Mult)))
        assert (pred_rho < 1) == (rho0 > thr)
        x = rho0 * _f1a_pi(ustar + 1e-7 * (B @ v))
        d0 = B.T @ _f1a_pi(x)
        for k in range(1, 41):
            x = x + f(_f1a_pi(x))
            if k in (3, 8, 40):
                pred = np.linalg.matrix_power(Mult, k) @ d0
                assert np.linalg.norm(B.T @ _f1a_pi(x) - pred) < 1e-4 * np.linalg.norm(pred)
        assert abs(np.linalg.norm(x) / np.sqrt(d) - rho0) < 1e-5  # radius drifts only by O(delta)
    # c < 0, odd block: linear norm collapse rho_l = rho_0 - l|c|, then a sign-flipping 2-cycle {r, r - |c|}
    K = S @ _f1a_blockdiag(_f1a_cpair(-0.05, 0.08), np.array([[-0.1]]), np.array([[-0.02]]), np.array([[-0.15]])) @ Si
    mus = np.linalg.eigvals(K)
    cneg = -0.4
    ustar, B, f = _f1a_ctrl_block(d, K, cneg, 0.0, 0.2, 1)
    x = 1.0 * ustar
    coef = []
    for _ in range(8):
        coef.append(x @ ustar / d)
        x = x + f(_f1a_pi(x))
    assert np.max(np.abs(np.array(coef) - np.array([1.0, 0.6, 0.2, -0.2, 0.2, -0.2, 0.2, -0.2]))) < 1e-12
    for rr in (0.2, 0.1):
        M1 = (rr * np.eye(5) + K) / (rr + cneg)
        M2 = ((abs(cneg) - rr) * np.eye(5) + K) / (abs(cneg) - rr + cneg)
        two = M2 @ M1
        ev2 = np.linalg.eigvals(two)
        claim = (1 + mus / rr) * (1 + mus / (abs(cneg) - rr))
        for z in claim:
            assert np.min(np.abs(ev2 - z)) < 1e-9
        x = rr * _f1a_pi(ustar + 1e-7 * (B @ v))
        d0 = B.T @ _f1a_pi(x)
        for k in range(1, 5):
            x = x + f(_f1a_pi(x))
            x = x + f(_f1a_pi(x))
            pred = np.linalg.matrix_power(two, k) @ d0
            assert np.linalg.norm(B.T @ _f1a_pi(x) - pred) < 1e-4 * np.linalg.norm(pred)
    # c < 0, J_T = 0: angular error amplified by exactly rho_0/(rho_0 - P|c|) before the collapse
    assert _f1a_gain(Fraction(-10, 4), 0, 0, 2) == Fraction(1, 1) / (1 - Fraction(2 * 4, 10))
    # c < 0 and rho_0/|c| integer: the state hits x = 0 exactly (Pi undefined) -- finite-time singularity
    ustar, B, f = _f1a_ctrl_block(d, np.zeros((5, 5)), -0.5, 0.0, 0.0, 1)
    x = 1.0 * ustar
    for _ in range(2):
        x = x + f(_f1a_pi(x))
    assert np.linalg.norm(x) < 1e-14


def test_f1a_s3_marginal_case_is_undecided_by_linearisation():
    # d = 2, f(u) = c u + s (u_2/sqrt 2)^3 R u:  J_T = c exactly (Re mu = c) for both signs s = -1 / +1
    R = np.array([[0, -1.0], [1, 0]])
    out = {}
    for sgn in (-1, +1):
        x = np.sqrt(2) * np.array([np.cos(0.5), np.sin(0.5)])
        for _ in range(3000):
            u = _f1a_pi(x)
            x = x + 1.0 * u + sgn * (u[1] / np.sqrt(2)) ** 3 * (R @ u)
        out[sgn] = abs(np.arctan2(x[1], x[0]))
    assert out[-1] < 0.5 and out[+1] > 2.0
    # stable sign: decay is only ~ 1/sqrt(log P): theta^-2 ~ theta_0^-2 + 2 sum_l 1/(rho_l + c)
    pred = 1 / np.sqrt(0.5**-2 + 2 * np.sum(1.0 / (1.0 + np.arange(1, 3001))))
    assert abs(out[-1] / pred - 1) < 0.08


def test_f1a_s3_extrapolation_gain_table():
    F_ = Fraction
    expect = {
        (F_(1), F_(-1)): (F_(3, 5), F_(2, 7), F_(1, 6)),
        (F_(1), F_(0)): (F_(4, 5), F_(4, 7), F_(4, 9)),
        (F_(1), F_(1, 2)): (F_(9, 10), F_(429, 560), F_(2431, 3584)),
        (F_(1), F_(1)): (F_(1), F_(1), F_(1)),
        (F_(1), F_(2)): (F_(6, 5), F_(8, 5), F_(2)),
        (F_(1), F_(4)): (F_(8, 5), F_(24, 7), F_(44, 7)),
        (F_(4), F_(0)): (F_(7, 8), F_(7, 10), F_(7, 12)),
        (F_(4), F_(2)): (F_(9, 8), F_(11, 8), F_(13, 8)),
        (F_(1, 2), F_(-4)): (F_(-1, 9), F_(-1, 429), F_(-7, 21879)),
    }
    for (kap, m), vals in expect.items():
        got = tuple(_f1a_gain(kap, m, 3, Pe) for Pe in (4, 6, 8))
        assert got == vals, (kap, m, got)
        for Pe, val in zip((4, 6, 8), vals):  # Gamma-ratio form (skip the poles of Gamma for the deadbeat rows)
            a = kap + m
            if not (a.denominator == 1 and a <= 0):
                g = _f1a_gamma_gain(float(kap), float(m), 1.0, 3, Pe)
                assert abs(g.real - float(val)) < 1e-12 and abs(g.imag) < 1e-12
    # closed forms: m = 0 -> (kappa+3)/(kappa+Pe);  m = 2 -> (kappa+Pe+1)/(kappa+4);  m = 1 -> 1
    for kap in (F_(1, 2), F_(1), F_(4)):
        for Pe in (4, 6, 8):
            assert _f1a_gain(kap, 0, 3, Pe) == (kap + 3) / (kap + Pe)
            assert _f1a_gain(kap, 2, 3, Pe) == (kap + Pe + 1) / (kap + 4)
            assert _f1a_gain(kap, 1, 3, Pe) == 1
    # polynomial (not exponential) sensitivity, real m = mu/c, P1 < P2:
    #   m >= 1:                  1 <= G <= ((kappa+P2)/(kappa+P1))^(m-1)
    #   -(kappa+P1) < m <= 1:    0 <  G <= ((kappa+P1+1)/(kappa+P2+1))^(1-m)
    for kap in (F_(1, 2), F_(1), F_(4)):
        for P1, P2 in ((3, 4), (3, 6), (3, 8), (1, 50)):
            for m in (F_(1), F_(3, 2), F_(2), F_(4), F_(9)):
                G = float(_f1a_gain(kap, m, P1, P2))
                assert 1 - 1e-12 <= G <= (float(kap + P2) / float(kap + P1)) ** (float(m) - 1) + 1e-12
            for m in (F_(1), F_(1, 2), F_(0), F_(-1)):
                G = float(_f1a_gain(kap, m, P1, P2))
                assert 0 < G <= (float(kap + P1 + 1) / float(kap + P2 + 1)) ** (1 - float(m)) + 1e-12


# --------------------------------------------------------------------------------------------------------------
# S4  terminal-only non-identifiability; truncated vs implicit gradients
# --------------------------------------------------------------------------------------------------------------


def _f1a_rot(phi):
    return np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])


def _f1a_angle(u, v):
    return float(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v))


def test_f1a_s4_rotation_family_finite_error_set():
    # CORRECTION: the rotation family reaches only P/gcd(k, P) distinct errors at depth P + k, not "any" error.
    phi0 = 0.9
    u0 = np.sqrt(2) * np.array([1.0, 0.0])
    for P in (3, 4, 6):
        tgt = _f1a_rot(phi0) @ u0
        for k in (1, 2, 3, 5, 6):
            errs = set()
            for j in range(-2 * P, 2 * P + 1):
                A = _f1a_rot((phi0 + 2 * pi * j) / P) - np.eye(2)
                u = u0.copy()
                for _ in range(P):
                    u = _f1a_pi(u + A @ u)
                assert np.linalg.norm(u - tgt) < 1e-12  # zero terminal loss for every member
                for _ in range(k):
                    u = _f1a_pi(u + A @ u)
                errs.add(round(float(np.mod(_f1a_angle(tgt, u), 2 * pi)), 8))
            g = gcd(k, P)
            pred = {round(float(np.mod(k * phi0 / P + 2 * pi * m * g / P, 2 * pi)), 8) for m in range(P // g)}
            assert errs == pred and len(errs) == P // g
            if k % P == 0:
                assert len(errs) == 1  # depth P + (multiple of P): the error is pinned to (k/P) phi0


def test_f1a_s4_affine_family_reaches_any_error():
    # F_a(u) = [[a-1, s(a)],[0,0]] u, s(a) = t0 a^P (a-1)/(a^P - 1): zero terminal loss at depth P for EVERY a > 0,
    # angular error at depth P + k equal to arctan(t0 a^P (a^k - 1)/(a^P - 1)), which sweeps (0, pi/2).
    a_, t0s = sp.symbols("a t0", positive=True)
    Ps, ks = 3, 2
    Bm = sp.Matrix([[a_, t0s * a_**Ps * (a_ - 1) / (a_**Ps - 1)], [0, 1]])
    vP = sp.simplify((Bm**Ps) * sp.Matrix([-t0s, 1]))
    vPk = sp.simplify((Bm ** (Ps + ks)) * sp.Matrix([-t0s, 1]))
    assert vP[0] == 0 and vP[1] == 1
    assert sp.simplify(vPk[0] - t0s * a_**Ps * (a_**ks - 1) / (a_**Ps - 1)) == 0
    t0, P = 0.7, 3
    u0 = _f1a_pi(np.array([-t0, 1.0]))
    tgt = np.sqrt(2) * np.array([0.0, 1.0])
    for k in (1, 3, 5):
        for eps in (0.01, 0.5, 1.0, 1.5):
            hfun = lambda a: t0 * (k / P if abs(a - 1) < 1e-12 else a**P * (a**k - 1) / (a**P - 1)) - np.tan(eps)
            a = brentq(hfun, 1e-9, 1e3, xtol=1e-15, rtol=1e-15)
            s = t0 * a**P * (a - 1) / (a**P - 1)
            A = np.array([[a - 1.0, s], [0.0, 0.0]])
            u = u0.copy()
            for _ in range(P):
                u = _f1a_pi(u + A @ u)
            assert np.linalg.norm(u - tgt) < 1e-10  # zero terminal loss
            for _ in range(k):
                u = _f1a_pi(u + A @ u)
            assert abs(abs(_f1a_angle(tgt, u)) - eps) < 1e-9  # prescribed error at depth P + k


def test_f1a_s4_bump_interpolation_prescribes_any_orbit_and_jacobian():
    # General non-identifiability: for distinct z_0..z_{n-1} on the sphere and ANY z_n, ANY matrices A_l, the smooth block
    #   F(u) = sum_l chi_l(u) [ (z_{l+1} - z_l) + A_l (u - z_l) ],  chi_l a C-infinity bump around z_l (disjoint supports)
    # realises Phi^l(z_0) = z_l exactly and DF(z_l) = A_l.  Zero terminal loss therefore constrains neither later
    # iterates nor any Jacobian along the trajectory.
    d, n = 3, 8
    rng = np.random.default_rng(12)
    Z = [_f1a_pi(rng.normal(size=d)) for _ in range(n + 1)]
    dmin = min(np.linalg.norm(Z[i] - Z[j]) for i in range(n) for j in range(i))
    eps = 0.4 * dmin
    A = [rng.normal(size=(d, d)) for _ in range(n)]

    def chi(t):  # exp(1 - 1/(1 - t^2)) on |t| < 1 (C-infinity, chi(0) = 1, flat at 0 to first order)
        t2 = np.sum(t * t) / eps**2
        return np.exp(1.0 - 1.0 / (1.0 - t2)) if t2 < 1 else 0.0

    def F(u):
        out = np.zeros(d, dtype=u.dtype)
        for l in range(n):
            out = out + chi(u - Z[l]) * ((Z[l + 1] - Z[l]) + A[l] @ (u - Z[l]))
        return out

    u = Z[0].copy()
    for l in range(1, n + 1):
        u = _f1a_pi(u + F(u))
        assert np.linalg.norm(u - Z[l]) < 1e-13  # prescribed orbit, including everything after depth P_train
    for l in (0, 3, n - 1):
        Jn = np.column_stack([(F(Z[l] + 1e-6 * e) - F(Z[l] - 1e-6 * e)) / 2e-6 for e in np.eye(d)])
        assert np.max(np.abs(Jn - A[l])) < 1e-6  # prescribed Jacobian at the visited iterate (chi is flat at its centre)


def test_f1a_s4_two_consecutive_depths_force_fixed_point_not_stability():
    # angle-doubling block F(u) = (u1^2 - u2^2, 2 u1 u2)/sqrt 2 - u.  theta_0 = 2 pi / 2^(P-1) reaches the target theta = 0
    # at depths P-1, P and stays there, yet the target is a repelling fixed point (multiplier exactly 2).
    Fd = lambda u: np.array([u[0] ** 2 - u[1] ** 2, 2 * u[0] * u[1]]) / np.sqrt(2) - u
    ustar = np.sqrt(2) * np.array([1.0, 0.0])
    Jn = np.column_stack([np.imag(Fd(ustar + 1e-30j * np.eye(2)[i])) / 1e-30 for i in range(2)])
    assert np.max(np.abs(Jn - np.eye(2))) < 1e-14 and np.linalg.norm(Fd(ustar)) < 1e-15  # c = 0, J_T = 1, M = 2
    P = 3
    th0 = 2 * pi / 2 ** (P - 1)
    errs = {}
    for eta in (0.0, 1e-9):
        u = np.sqrt(2) * np.array([np.cos(th0 + eta), np.sin(th0 + eta)])
        e = []
        for _ in range(12):
            e.append(abs(np.arctan2(u[1], u[0])))
            u = _f1a_pi(u + Fd(u))
        errs[eta] = np.array(e)
    assert errs[0.0][P - 1] < 1e-14 and errs[0.0][P] < 1e-14  # zero loss at depths P-1 and P
    ratios = errs[1e-9][P:11] / errs[1e-9][P - 1 : 10]
    assert np.max(np.abs(ratios - 2.0)) < 1e-6  # perturbation doubles every step
    assert abs(errs[1e-9][11] / (1e-9 * 2**11) - 1) < 1e-6


def test_f1a_s4_truncated_vs_implicit_gradient():
    d, r, c = 9, 7, 0.8
    ustar, W1, W2 = _f1a_planted(d, r, c, 0.9, 3)
    phi = lambda u, W2_: _f1a_pi(u + _f1a_block(u, W1, W2_))
    tgt = _f1a_pi(np.random.default_rng(9).normal(size=d))
    loss = lambda u: 0.5 * np.sum((u - tgt) ** 2)
    h = np.tanh(W1 @ ustar)
    J = _f1a_jac(ustar, W1, W2)
    Pp = np.eye(d) - np.outer(ustar, ustar) / d
    A = Pp @ (np.eye(d) + J) / (1 + c)
    rho = np.max(np.abs(np.linalg.eigvals(A)))
    assert rho < 1
    gl = ustar - tgt
    lam_imp = np.linalg.solve(np.eye(d) - A.T, gl)
    W2bar_imp = np.outer(Pp @ lam_imp / (1 + c), h)  # implicit (fixed-point) gradient

    def fixed_point(W2_):
        u = ustar.copy()
        for _ in range(400):
            u = phi(u, W2_)
        return u

    D = np.random.default_rng(1).normal(size=W2.shape)
    fd = (loss(fixed_point(W2 + 1e-6 * D)) - loss(fixed_point(W2 - 1e-6 * D))) / 2e-6
    assert abs(fd - np.sum(W2bar_imp * D)) < 1e-7
    rel = []
    for Ptr in (1, 2, 3, 4, 6, 8, 16, 32):
        ubar, W2bar = gl.copy(), np.zeros_like(W2)
        for _ in range(Ptr):  # truncated P-step backprop along the constant trajectory u_l = u*
            ybar = Pp @ ubar / (1 + c)
            W2bar += np.outer(ybar, h)
            ubar = (np.eye(d) + J).T @ ybar
        pred = np.outer(Pp @ (np.linalg.matrix_power(A.T, Ptr) @ lam_imp) / (1 + c), h)
        assert np.linalg.norm((W2bar_imp - W2bar) - pred) < 1e-12  # exact truncation identity
        rel.append(np.linalg.norm(W2bar - W2bar_imp) / np.linalg.norm(W2bar_imp))
    assert all(x > y for x, y in zip(rel, rel[1:]))
    assert abs((rel[-1] / rel[-2]) ** (1 / 16) / rho - 1) < 0.02  # truncation error decays like rho(M)^P
    assert rel[2] > 0.3  # at P_train = 3 the truncated gradient is far from the implicit one


# --------------------------------------------------------------------------------------------------------------
# S5  Lyapunov statement
# --------------------------------------------------------------------------------------------------------------


def test_f1a_s5_lyapunov_and_visited_iterate_counterexample():
    # (a) decrease on a forward-invariant sublevel set => V(u_P) <= gamma^P V(u_0) for all P
    a = 0.6
    g = lambda th: th - a * np.sin(th)
    V = lambda th: th * th
    gamma = max(V(g(t)) / V(t) for t in np.linspace(1e-6, 1.0, 4001))  # sup over the sublevel set {V <= 1}
    assert gamma < 1
    for th0 in (1.0, -0.8, 0.3):
        th = th0
        for Pq in range(1, 40):
            th = g(th)
            assert V(th) <= gamma**Pq * V(th0) * (1 + 1e-12)
    # (b) decrease enforced only at the visited iterates u_0..u_{P_train}: rotation theta_l = theta_0 + l phi
    phi, th0 = 0.3, -1.0
    Vs = np.array([(th0 + l * phi) ** 2 for l in range(8)])
    ratios = Vs[1:] / Vs[:-1]
    assert np.all(ratios[:3] <= 0.49 + 1e-12)  # V(u_{l+1}) <= 0.49 V(u_l) for l = 0, 1, 2 (P_train = 3)
    assert abs(ratios[3] - 4.0) < 1e-9 and np.all(ratios[3:] > 1.8)  # ... and V grows at every later depth
    # realised by the post-norm block F(u) = (R_phi - I) u
    u = np.sqrt(2) * np.array([np.cos(th0), np.sin(th0)])
    A = _f1a_rot(phi) - np.eye(2)
    for l in range(7):
        assert abs(np.arctan2(u[1], u[0]) ** 2 - Vs[l]) < 1e-12
        u = _f1a_pi(u + A @ u)


def test_f1a_s5_kantorovich_type_certificate():
    # circle map g(th) = th - a sin(th) realised as the post-norm block F(u) = (R(-a u_2/sqrt 2) - I) u.
    # kappa(th) = |g'(th)| = |1 - a cos th| has Lipschitz constant L = a.  Data at the last training iterate:
    # m = kappa(th_P), s = |g(th_P) - th_P|.  If h = 2 L s/(1-m)^2 < 1 then (S5.3)
    #   r_- = (1-m)(1 - sqrt(1-h))/L,  q = 1 - (1-m) sqrt(1-h),  dist(u_{P+k}, u*) <= q^k s/(1-q) for all k.
    a = 0.6
    L = a
    Fc = lambda u: _f1a_rot(-a * u[1] / np.sqrt(2)) @ u - u
    certified = 0
    for thP in (0.05, 0.1, 0.2, 0.3, 0.4, -0.25):
        m = abs(1 - a * np.cos(thP))
        s = abs(a * np.sin(thP))
        hK = 2 * L * s / (1 - m) ** 2
        assert hK < 1
        rminus = (1 - m) * (1 - np.sqrt(1 - hK)) / L
        q = 1 - (1 - m) * np.sqrt(1 - hK)
        assert q < 1 and abs(s + m * rminus + L * rminus**2 / 2 - rminus) < 1e-14  # r_- solves the invariance equation
        assert abs(q - (m + L * rminus)) < 1e-14
        assert abs(rminus - 2 * s / ((1 - m) * (1 + np.sqrt(1 - hK)))) < 1e-14 and s / (1 - m) <= rminus <= 2 * s / (1 - m)
        u = np.sqrt(2) * np.array([np.cos(thP), np.sin(thP)])
        for k in range(60):
            th = np.arctan2(u[1], u[0])
            assert abs(th - thP) <= rminus + 1e-14  # iterates stay in the certified cap
            assert abs(th) <= q**k * rminus + 1e-14  # dist(Phi^k(ubar), u*) <= q^k r_-  (fixed point theta = 0)
            assert q**k * rminus <= q**k * s / (1 - q) + 1e-15  # r_- is the sharper of the two a-priori radii
            u = _f1a_pi(u + Fc(u))
        certified += 1
    assert certified == 6
    # the certificate is sufficient, not necessary: theta_P = 0.5 has h > 1 although the iteration converges
    m, s = abs(1 - a * np.cos(0.5)), a * np.sin(0.5)
    assert 2 * L * s / (1 - m) ** 2 > 1
    # sharpness of the 2 L s <= (1-m)^2 threshold for the quadratic majorant t -> s + m t + L t^2/2
    m, L2 = 0.5, 1.0
    for s, has_fp in ((0.124, True), (0.126, False)):
        t = 0.0
        for _ in range(100000):
            t = s + m * t + L2 * t * t / 2
            if t > 1e6:
                break
        assert (t < 1e6) == has_fp  # threshold s = (1-m)^2/(2L) = 0.125


# --------------------------------------------------------------------------------------------------------------
# S6  halting with a KL prior (soft Snell envelope)
# --------------------------------------------------------------------------------------------------------------


def test_f1a_s6_gibbs_snell_symbolic():
    P = 3
    beta, lam0 = sp.symbols("beta lambda0", positive=True)
    ell = sp.symbols("ell1:4", real=True)
    p0 = [lam0, lam0 * (1 - lam0), (1 - lam0) ** 2]
    assert sp.simplify(sum(p0) - 1) == 0
    Z = sum(p0[l] * sp.exp(-ell[l] / beta) for l in range(P))
    qstar = [p0[l] * sp.exp(-ell[l] / beta) / Z for l in range(P)]
    Lfun = lambda q: sum(q[l] * ell[l] + beta * q[l] * sp.log(q[l] / p0[l]) for l in range(P))
    assert sp.simplify(sp.expand_log(Lfun(qstar) + beta * sp.log(Z), force=True)) == 0  # L(q*) = -beta log Z
    W = [None] * P
    W[P - 1] = ell[P - 1]
    for l in range(P - 2, -1, -1):
        W[l] = -beta * sp.log(lam0 * sp.exp(-ell[l] / beta) + (1 - lam0) * sp.exp(-W[l + 1] / beta))
    assert sp.simplify(sp.exp(-W[0] / beta) - Z) == 0  # recursion unrolls to the Gibbs partition function
    for l in range(P):
        assert sp.simplify(sp.diff(W[0], ell[l]) - qstar[l]) == 0  # dW_1/d ell_l = q*_l
    for l in range(P - 1):
        lam_star = qstar[l] / (1 - sum(qstar[:l]))
        odds_ratio = (lam_star / (1 - lam_star)) / ((lam0 / (1 - lam0)) * sp.exp((W[l + 1] - ell[l]) / beta))
        assert sp.simplify(odds_ratio - 1) == 0  # logit lam*_l = logit lam0 + (W_{l+1} - ell_l)/beta
    # KKT on the simplex: d/dq_l [L - nu (sum q - 1)] = ell_l + beta log(q_l/p0_l) + beta - nu vanishes at q* with the
    # SAME multiplier nu = beta - beta log Z for every l; Hessian = beta diag(1/q_l) > 0 => unique global minimiser
    qs = sp.symbols("q1:4", positive=True)
    Lq = Lfun(list(qs))
    for l in range(P):
        dl = sp.diff(Lq, qs[l])
        assert sp.simplify(dl - (ell[l] + beta * sp.log(qs[l] / p0[l]) + beta)) == 0
        at_star = ell[l] + beta * sp.expand_log(sp.log(sp.exp(-ell[l] / beta) / Z), force=True)  # q*_l/p0_l = e^{-ell_l/beta}/Z
        assert sp.simplify(at_star + beta * sp.log(Z)) == 0
        assert sp.simplify(qstar[l] / p0[l] - sp.exp(-ell[l] / beta) / Z) == 0
    assert sp.hessian(Lq, qs) == sp.diag(*[beta / qv for qv in qs])


@_f1a_mp80
def test_f1a_s6_numeric_optimum_limits_and_adjoint():
    rng = np.random.default_rng(0)
    for P in (1, 2, 3, 8, 13):
        ell = rng.normal(size=P)
        beta, lam0 = 0.6, 0.25
        W, logits, q = _f1a_soft_snell(ell, beta, np.log(lam0), np.log1p(-lam0))
        p0 = np.append(lam0 * (1 - lam0) ** np.arange(P - 1), (1 - lam0) ** (P - 1))
        qg = p0 * np.exp(-ell / beta)
        Zg = qg.sum()
        assert np.max(np.abs(q - qg / Zg)) < 1e-13 and abs(W[0] + beta * np.log(Zg)) < 1e-13
        assert np.max(np.abs(_f1a_q_from_logits(logits) - q)) < 1e-13  # hazards reproduce q*
        assert abs(_f1a_L_of_logits(logits, ell, beta, lam0) - W[0]) < 1e-12  # L(q*) = W_1
        for _ in range(20):  # global minimum: random hazards never beat W_1
            assert _f1a_L_of_logits(rng.normal(size=P - 1) * 2, ell, beta, lam0) >= W[0] - 1e-12
        for l in range(P):  # exact adjoint dW_1/d ell_l = q*_l (complex-step-free 4th-order FD)
            fun = lambda t, l=l: _f1a_soft_snell(ell + t * np.eye(P)[l], beta, np.log(lam0), np.log1p(-lam0))[0][0]
            assert abs(_f1a_fd4(fun, 1e-2) - q[l]) < 1e-9
    ell = np.array([0.9, 0.4, 0.55, 0.1, 0.3, 0.8])
    p0 = np.append(0.3 * 0.7 ** np.arange(5), 0.7**5)
    W, _, q = _f1a_soft_snell(ell, 1e-4, np.log(0.3), np.log(0.7))  # beta -> 0: hard stopping (Snell envelope)
    snell = np.minimum.accumulate(ell[::-1])[::-1]
    assert np.max(np.abs(W - snell)) < 2e-3 and abs(q[3] - 1) < 1e-12
    assert abs(W[0] - (0.1 - 1e-4 * np.log(p0[3]))) < 1e-12  # first-order correction -beta log p0(l*)
    W, _, q = _f1a_soft_snell(ell, 1e6, np.log(0.3), np.log(0.7))  # beta -> inf: prior
    assert np.max(np.abs(q - p0)) < 1e-6 and abs(W[0] - p0 @ ell) < 1e-6
    var = p0 @ ell**2 - (p0 @ ell) ** 2
    W, _, _ = _f1a_soft_snell(ell, 50.0, np.log(0.3), np.log(0.7))
    assert abs(W[0] - (p0 @ ell - var / (2 * 50.0))) < 1e-5  # W_1 = E_p0 ell - Var_p0(ell)/(2 beta) + O(beta^-2)
    # 80-digit check of the recursion against the Gibbs closed form
    ellm = [mp.mpf(str(x)) for x in ell]
    b_, l0 = mp.mpf("0.37"), mp.mpf("0.3")
    Wm = ellm[-1]
    for l in range(4, -1, -1):
        Wm = -b_ * mp.log(l0 * mp.exp(-ellm[l] / b_) + (1 - l0) * mp.exp(-Wm / b_))
    Zm = sum((l0 if l < 5 else 1) * (1 - l0) ** l * mp.exp(-ellm[l] / b_) for l in range(6))
    assert abs(Wm + b_ * mp.log(Zm)) < mp.mpf(10) ** (-75)
    W64 = _f1a_soft_snell(ell, 0.37, np.log(0.3), np.log(0.7))[0][0]
    assert abs(W64 - float(Wm)) < 1e-14


def test_f1a_s6_logit_gradient_for_non_optimal_policy():
    rng = np.random.default_rng(3)
    for P in (2, 4, 7):
        ell = rng.normal(size=P)
        a = rng.normal(size=P - 1) * 1.5
        beta, lam0 = 0.45, 0.35
        a0 = np.log(lam0 / (1 - lam0))
        lam = np.append(_f1a_sigmoid(a), 1.0)
        S = np.concatenate([[1.0], np.cumprod(1 - lam[:-1])])
        q = lam * S
        V = np.empty(P)
        V[-1] = ell[-1]
        for l in range(P - 2, -1, -1):
            kl = lam[l] * np.log(lam[l] / lam0) + (1 - lam[l]) * np.log((1 - lam[l]) / (1 - lam0))
            V[l] = lam[l] * ell[l] + beta * kl + (1 - lam[l]) * V[l + 1]
        assert abs(V[0] - _f1a_L_of_logits(a, ell, beta, lam0)) < 1e-12  # KL chain rule: L = V_1
        grad = S[:-1] * lam[:-1] * (1 - lam[:-1]) * (ell[:-1] - V[1:] + beta * (a - a0))
        for l in range(P - 1):
            cs = np.imag(_f1a_L_of_logits_complex(a + 1e-30j * np.eye(P - 1)[l], ell, beta, lam0)) / 1e-30
            assert abs(cs - grad[l]) < 1e-13
        # equivalent "cost-to-go" form:  q_l (1-lam_l) c_l - lam_l sum_{j>l} q_j c_j,  c_j = ell_j + beta log(q_j/p0_j)
        p0 = np.append(lam0 * (1 - lam0) ** np.arange(P - 1), (1 - lam0) ** (P - 1))
        cj = ell + beta * np.log(q / p0)
        alt = np.array([q[l] * (1 - lam[l]) * cj[l] - lam[l] * np.sum(q[l + 1 :] * cj[l + 1 :]) for l in range(P - 1)])
        assert np.max(np.abs(alt - grad)) < 1e-12
        for l in range(P):  # dL/d ell_l = q_l for ANY policy
            fun = lambda t, l=l: _f1a_L_of_logits(a, ell + t * np.eye(P)[l], beta, lam0)
            assert abs(_f1a_fd4(fun, 1e-2) - q[l]) < 1e-11
        # the gradient vanishes exactly at the soft-Snell hazards
        Wst, logit_st, _ = _f1a_soft_snell(ell, beta, np.log(lam0), np.log1p(-lam0))
        lam_s = np.append(_f1a_sigmoid(logit_st), 1.0)
        S_s = np.concatenate([[1.0], np.cumprod(1 - lam_s[:-1])])
        g_s = S_s[:-1] * lam_s[:-1] * (1 - lam_s[:-1]) * (ell[:-1] - Wst[1:] + beta * (logit_st - a0))
        assert np.max(np.abs(g_s)) < 1e-13


def _f1a_L_of_logits_complex(a, ell, beta, lam0):
    P = len(ell)
    lam = np.append(1.0 / (1.0 + np.exp(-a)), 1.0)
    S = np.concatenate([[1.0], np.cumprod(1 - lam[:-1])])
    q = lam * S
    p0 = np.append(lam0 * (1 - lam0) ** np.arange(P - 1), (1 - lam0) ** (P - 1))
    return np.sum(q * ell + beta * q * np.log(q / p0))


def test_f1a_s6_infinite_horizon_contraction_moduli():
    lam0, beta = 0.3, 0.5
    T = lambda Wn, e: -beta * np.logaddexp(np.log(lam0) - e / beta, np.log1p(-lam0) - Wn / beta)
    # Z = exp(-W/beta) linearises the operator: Z = lam0 e^{-ell/beta} + (1 - lam0) Z o Phi  (modulus exactly 1 - lam0)
    for Wn, e in ((0.3, 1.1), (-2.0, 0.4)):
        assert abs(np.exp(-T(Wn, e) / beta) - (lam0 * np.exp(-e / beta) + (1 - lam0) * np.exp(-Wn / beta))) < 1e-14
    # closed form of the fixed point along an orbit: W*(u_k) = -beta log sum_j lam0 (1-lam0)^j e^{-ell_{k+j}/beta}
    ellseq = 2.0 * 0.6 ** np.arange(0, 200)
    Wfix = np.zeros(200)
    Wfix[-1] = ellseq[-1]
    for k in range(198, -1, -1):
        Wfix[k] = T(Wfix[k + 1], ellseq[k])
    series = -beta * np.log(np.sum(lam0 * (1 - lam0) ** np.arange(120) * np.exp(-ellseq[:120] / beta)))
    assert abs(Wfix[0] - series) < 1e-12
    # W-space: contraction only on the bounded invariant interval, modulus kappa = (1-lam0)/((1-lam0)+lam0 e^{-Delta/beta})
    for Delta in (0.1, 1.0, 5.0):
        kappa = (1 - lam0) / ((1 - lam0) + lam0 * np.exp(-Delta / beta))
        lo, hi = 0.0, Delta + beta * np.log(1 / lam0)
        Wg = np.linspace(lo, hi, 4001)
        best = 0.0
        for e in (0.0, Delta):
            tv = T(Wg, e)
            assert tv.min() >= lo - 1e-12 and tv.max() <= hi + 1e-12  # invariance of the order interval
            best = max(best, np.max(np.abs(np.diff(tv) / np.diff(Wg))))
        assert best <= kappa + 1e-12 and best > kappa - 1e-3  # kappa is attained (ell = ell_max, W o Phi = ell_min)
        assert kappa > 1 - lam0
        # exact derivative at the worst point
        dT = (1 - lam0) * np.exp(-lo / beta) / (lam0 * np.exp(-Delta / beta) + (1 - lam0) * np.exp(-lo / beta))
        assert abs(dT - kappa) < 1e-14
    # CORRECTION: no uniform contraction on all of sup-norm space (Lipschitz ratio -> 1 as W -> -infinity)
    assert abs(abs(T(-50.0, 0.0) - T(-51.0, 0.0)) - 1.0) < 1e-12
    # Banach iteration from W = 0 converges at least at rate kappa on a periodic orbit (finite state space)
    ells = np.array([0.2, 1.3, 0.7, 0.05, 0.9])  # 5-cycle: Phi(i) = i+1 mod 5
    Delta = ells.max() - ells.min()
    kappa = (1 - lam0) / ((1 - lam0) + lam0 * np.exp(-Delta / beta))
    Z = np.linalg.solve(np.eye(5) - (1 - lam0) * np.roll(np.eye(5), 1, axis=1), lam0 * np.exp(-ells / beta))
    Wstar = -beta * np.log(Z)
    Wk = np.full(5, ells.min())
    prev = np.max(np.abs(Wk - Wstar))
    for _ in range(40):
        Wk = T(np.roll(Wk, -1), ells)
        cur = np.max(np.abs(Wk - Wstar))
        assert cur <= kappa * prev + 1e-15
        prev = cur
    assert prev < 1e-4


def test_f1a_s6_horizon_mismatch_of_optimal_hazards():
    gam, V0, beta, lam0 = 0.6, 2.0, 0.2, 0.3
    ellseq = V0 * gam ** np.arange(1, 400)  # ell_l = V(u_l), exact Lyapunov decrease
    Zinf = np.empty(399)
    Zinf[-1] = np.exp(-ellseq[-1] / beta)
    for k in range(397, -1, -1):
        Zinf[k] = lam0 * np.exp(-ellseq[k] / beta) + (1 - lam0) * Zinf[k + 1]
    Winf = -beta * np.log(Zinf)
    a0 = np.log(lam0 / (1 - lam0))
    logit_inf_all = a0 + (Winf[1:] - ellseq[:-1]) / beta
    last = {}
    for P in (3, 4, 6, 8):
        W, logit_P, q = _f1a_soft_snell(ellseq[:P], beta, np.log(lam0), np.log1p(-lam0))
        da = logit_P - logit_inf_all[: P - 1]
        l = np.arange(1, P)
        exact = -np.log1p((1 - lam0) ** (P - l - 1) * (np.exp(-ellseq[P - 1] / beta) - Zinf[P - 1]) / Zinf[l])
        assert np.max(np.abs(da - exact)) < 1e-12  # exact mis-specification formula
        assert abs(da[-1] - (ellseq[P - 1] - Winf[P - 1]) / beta) < 1e-12  # worst at l = P - 1
        assert np.all(da > 0) and np.all(np.diff(da) > 0)  # horizon-P gate halts too eagerly, worst just before P
        assert np.all(np.abs(da) <= abs(ellseq[P - 1] - Winf[P - 1]) / beta + 1e-12)
        # interpretable exact form: da_l = -log(1 - S_l eps_P), S_l = prod_{j=l+1}^{P-1} (1 - lam^inf_j) the
        # infinite-horizon survival probability from depth l+1 to P, eps_P = 1 - exp((W^inf_P - ell_P)/beta)
        lam_inf = _f1a_sigmoid(logit_inf_all[: P - 1])
        surv = np.array([np.prod(1 - lam_inf[li:]) for li in range(1, P)])  # l = 1..P-1 -> prod_{j=l+1}^{P-1}
        eps_P = -np.expm1((Winf[P - 1] - ellseq[P - 1]) / beta)
        assert np.max(np.abs(da + np.log1p(-surv * eps_P))) < 1e-12
        last[P] = da[-1]
    assert last[3] > last[4] > last[6] > last[8] > 0
    assert abs(last[3] - 1.322884) < 1e-5 and abs(last[8] - 0.082961) < 1e-5
    # Lyapunov case: infinite-horizon optimal hazard is increasing along the orbit, bounded by lam0, with the bracket
    # a0 - V/beta <= logit lam*(u) <= a0 - (1-gamma) V / ((1 - (1-lam0) gamma) beta)
    Vs = ellseq[:60]
    li = logit_inf_all[:60]
    assert np.all(np.diff(li) > 0) and np.all(li < a0)
    assert np.all(li >= a0 - Vs / beta - 1e-12)
    assert np.all(li <= a0 - (1 - gam) * Vs / ((1 - (1 - lam0) * gam) * beta) + 1e-12)


def test_f1a_s6_linear_gate_is_chordal_lyapunov_gate():
    # On the RMS sphere |u - t|^2 = 2d - 2<u,t> is AFFINE in u, so the linear gate sigmoid(<w,u> + b) with
    # w = (2 kappa/beta) t, b = a0 - 2 d kappa/beta has logit exactly a0 - kappa V(u)/beta, V = chordal Lyapunov function.
    d, c, beta, lam0 = 6, 1.0, 0.8, 0.3
    rng = np.random.default_rng(0)
    ustar = _f1a_pi(rng.normal(size=d))
    a0 = np.log(lam0 / (1 - lam0))
    u = _f1a_pi(ustar + 0.5 * rng.normal(size=d))
    orbit = []
    for _ in range(260):  # J_T = 0 block: tan(angle) contracts by 1/(1+c) per step
        orbit.append(u)
        u = _f1a_pi(u + c * ustar * (ustar @ u) / d)
    orbit = np.array(orbit)
    V = np.sum((orbit - ustar) ** 2, axis=1)
    assert np.max(np.abs(V - (2 * d - 2 * orbit @ ustar))) < 1e-12  # affine identity on the sphere
    n = 30  # V falls from 1.2 to ~1e-18 in 30 steps; beyond ~50 steps it sits on the binary64 rounding floor (~1e-31)
    gam_plus = np.max(V[1 : n + 1] / V[:n])
    assert 0.25 < gam_plus < 0.29  # Lyapunov decrease V o Phi <= gamma_+ V along the orbit (-> 1/(1+c)^2 = 1/4)
    Z = np.empty(260)
    Z[-1] = np.exp(-V[-1] / beta)
    for k in range(258, -1, -1):
        Z[k] = lam0 * np.exp(-V[k] / beta) + (1 - lam0) * Z[k + 1]
    Winf = -beta * np.log(Z)
    opt_logit = a0 + (Winf[1 : n + 1] - V[:n]) / beta  # infinite-horizon optimal hazard logits along the orbit
    kap_minus = (1 - gam_plus) / (1 - (1 - lam0) * gam_plus)
    for kappa, sign in ((1.0, +1), (kap_minus, -1)):
        w, b = (2 * kappa / beta) * ustar, a0 - 2 * d * kappa / beta
        gate_logit = orbit[:n] @ w + b
        assert np.max(np.abs(gate_logit - (a0 - kappa * V[:n] / beta))) < 1e-11  # linear gate == chordal gate
        assert np.all(sign * (opt_logit - gate_logit) >= -1e-10)  # bracket: kappa = 1 from below, kappa_- from above
    # hence SOME linear gate is within (1 - kappa_-) V/beta of the optimal logit, uniformly along the orbit
    w, b = (2 * kap_minus / beta) * ustar, a0 - 2 * d * kap_minus / beta
    assert np.all(np.abs(opt_logit - (orbit[:n] @ w + b)) <= (1 - kap_minus) * V[:n] / beta + 1e-10)
    # hazard rises monotonically towards lam0 (strictness is only resolvable in binary64 while V > 1e-12)
    assert np.all(np.diff(opt_logit[:20]) > 0) and np.all(np.diff(opt_logit) >= 0) and np.all(opt_logit <= a0)


def test_f1a_s6_lyapunov_optimal_stopping_depth():
    def nstar(V0, gam, tau):  # closed form: first n with V_n (1 - gamma) <= tau
        x = V0 * (1 - gam) / tau
        return 0 if x <= 1 else int(np.ceil(np.log(x) / np.log(1 / gam) - 1e-12))

    rng = np.random.default_rng(1)
    n = np.arange(0, 3000)
    for _ in range(300):
        V0, gam, tau = np.exp(rng.uniform(-3, 5)), rng.uniform(0.05, 0.98), np.exp(rng.uniform(-6, 1))
        cost = V0 * gam**n + tau * n
        assert cost[nstar(V0, gam, tau)] <= cost.min() * (1 + 1e-12)
    V0, gam, tau = 2.0, 0.6, 0.05
    ns = nstar(V0, gam, tau)
    assert ns == 6 and V0 * gam**ns <= tau / (1 - gam) < V0 * gam ** (ns - 1)  # threshold rule V <= tau/(1-gamma)
    ells = V0 * gam ** np.arange(0, 60)  # depths 0..59
    hard = np.min(ells + tau * np.arange(60))
    prev_gap = np.inf
    for beta in (0.5, 0.05, 0.005, 0.0005, 0.00005):  # 1 - lam0 = exp(-tau/beta): per-step cost tau survives beta -> 0
        log1m = -tau / beta
        loglam = np.log(-np.expm1(log1m))
        W, _, q = _f1a_soft_snell(ells, beta, loglam, log1m)
        gap = abs(W[0] - hard)
        assert gap < prev_gap
        prev_gap = gap
        assert int(np.argmax(q)) == ns
    assert prev_gap < 1e-4 and q[ns] > 0.999
    # two-sided decrease gamma_- V <= V o Phi <= gamma_+ V: n* is bracketed by the two closed forms
    gm, gp = 0.5, 0.8
    for seed in range(40):
        rg = np.random.default_rng(seed)
        Vn = 3.0 * np.concatenate([[1.0], np.cumprod(rg.uniform(gm, gp, size=400))])
        nb = int(np.argmin(Vn + tau * np.arange(401)))
        lo = int(np.ceil(max(0.0, np.log(3.0 * (1 - gp) / tau) / np.log(1 / gm)) - 1e-12))
        hi = int(np.ceil(max(0.0, np.log(3.0 * (1 - gm) / tau) / np.log(1 / gp)) - 1e-12))
        assert lo <= nb <= hi, (lo, nb, hi)


# --------------------------------------------------------------------------------------------------------------
# low-mantissa (1,8,7) stability, adversarial edges, complexity model
# --------------------------------------------------------------------------------------------------------------


def test_f1a_low_mantissa_187_stability():
    x = np.random.default_rng(0).normal(size=4000) * np.exp(np.random.default_rng(1).uniform(-20, 20, size=4000))
    x32 = x.astype(np.float32).astype(np.float64)
    assert np.array_equal(_f1a_rn187(x32), _f1a_rn_bits(x32, 8))  # bit trick == round-to-8-significant-bits (RNE)
    assert np.max(np.abs(_f1a_rn187(x32) - x32) / np.abs(x32)) <= 2.0**-8
    try:  # cross-check against the shared simulator when it is importable (not required: this file is self-contained)
        import os, sys

        vdir = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, vdir)
        try:
            import float_formats as ff
        finally:
            sys.path.remove(vdir)
        assert np.array_equal(_f1a_rn187(x), ff.rn_1_8_7(x).astype(np.float64))
    except ImportError:
        pass
    u187 = 2.0**-8
    for d, r, c in ((16, 12, 0.8), (64, 32, 1.5), (61, 17, 1.5)):  # includes a prime, non-divisible length
        ustar, W1, W2 = _f1a_planted(d, r, c, 0.9, 3)
        A = (np.eye(d) - np.outer(ustar, ustar) / d) @ (np.eye(d) + _f1a_jac(ustar, W1, W2)) / (1 + c)
        assert np.max(np.abs(np.linalg.eigvals(A))) < 1
        amp, Ak = 0.0, np.eye(d)
        for _ in range(120):
            amp += np.linalg.norm(Ak, 2)
            Ak = Ak @ A
        floors = {}
        for p in (8, 12, 16):
            rnd = _f1a_rn187 if p == 8 else (lambda z, p=p: _f1a_rn_bits(z, p))
            u = rnd(_f1a_pi(ustar + 0.05 * np.random.default_rng(2).normal(size=d)))
            errs = []
            for _ in range(160):
                u = rnd(_f1a_pi(u + _f1a_block(u, W1, W2)))  # state stored in the low-mantissa format every step
                errs.append(np.linalg.norm(u - ustar))
            floors[p] = max(errs[80:])
            bound = 2.0**-p * np.sqrt(d) * amp  # first-order bound  u sqrt(d) sum_k ||DPhi(u*)^k||_2
            assert floors[p] <= bound, (d, p, floors[p], bound)
            assert floors[p] >= 0.02 * bound  # ... and the bound is not vacuous
        assert floors[8] <= u187 * np.sqrt(d) * amp
        assert 4 < floors[8] / floors[12] < 64 and 4 < floors[12] / floors[16] < 64  # error floor is O(u)
    # reverse mode along the (1,8,7)-rounded trajectory: gradient error is O(u) (measured, first order)
    d, r, P = 16, 12, 3
    ustar, W1, W2 = _f1a_planted(d, r, 0.8, 0.9, 3)
    tgt = _f1a_pi(np.random.default_rng(4).normal(size=d))
    u0 = _f1a_pi(ustar + 0.3 * np.random.default_rng(5).normal(size=d))

    def grad_along(rnd):
        us, ys = [rnd(u0)], []
        for _ in range(P):
            y = us[-1] + _f1a_block(us[-1], W1, W2)
            ys.append(y)
            us.append(rnd(_f1a_pi(y)))
        ubar = us[-1] - tgt
        W2b = np.zeros_like(W2)
        for l in range(P - 1, -1, -1):
            ybar = _f1a_dpi_apply(ys[l], ubar)
            h = np.tanh(W1 @ us[l])
            W2b += np.outer(ybar, h)
            ubar = ybar + W1.T @ ((1 - h * h) * (W2.T @ ybar))
        return W2b

    g_exact = grad_along(lambda z: z)
    rel = {p: np.linalg.norm(grad_along(lambda z, p=p: _f1a_rn_bits(z, p)) - g_exact) / np.linalg.norm(g_exact) for p in (8, 12, 16)}
    assert rel[8] < 0.05 and 4 < rel[8] / rel[12] < 64 and 4 < rel[12] / rel[16] < 64


def test_f1a_power_iteration_estimator_and_generic_nonnormality():
    # k JVPs v -> M v = P_perp (v + J v)/(1+c) plus an AR(2) finish on the last three Krylov vectors.
    # Converges like (|lambda_3|/|lambda_1|)^k: an ESTIMATE of rho(M), not a rigorous certificate.
    for c, scale in ((0.8, 0.9), (0.1, 1.6)):
        d, r = 12, 8
        ustar, W1, W2 = _f1a_planted(d, r, c, scale, 0)
        B = _f1a_tbasis(ustar)
        M = (np.eye(d - 1) + B.T @ _f1a_jac(ustar, W1, W2) @ B) / (1 + c)
        rho = np.max(np.abs(np.linalg.eigvals(M)))
        h = np.tanh(W1 @ ustar)

        def Mv(v):
            wv = v + W2 @ ((1 - h * h) * (W1 @ v))
            wv -= ustar * (ustar @ wv) / d
            return wv / (1 + c)

        v = np.random.default_rng(7).normal(size=d)
        v -= ustar * (ustar @ v) / d
        v /= np.linalg.norm(v)
        v0 = v.copy()
        errs = {}
        logn = 0.0
        for k in range(1, 41):
            wv = Mv(v)
            nk = np.linalg.norm(wv)
            logn += np.log(nk)
            v = wv / nk
            if k in (20, 40):
                z1 = Mv(v)
                z2 = Mv(z1)
                G = np.array([[z1 @ z1, z1 @ v], [z1 @ v, v @ v]])
                a, b = np.linalg.solve(G, np.array([z2 @ z1, z2 @ v]))
                errs[k] = abs(np.max(np.abs(np.roots([1, -a, -b]))) / rho - 1)
        assert errs[20] < 2e-3 and errs[40] < 1e-5, errs
        # rigorous by-product: |M^k v0| is a LOWER bound on the worst-case k-step gain ||M^k||_2
        for k in (1, 3, 5, 40):
            assert np.linalg.norm(np.linalg.matrix_power(M, k) @ (B.T @ v0)) <= np.linalg.norm(np.linalg.matrix_power(M, k), 2) + 1e-12
        assert abs(np.exp(logn) - np.linalg.norm(np.linalg.matrix_power(M, 40) @ (B.T @ v0))) < 1e-9 * np.exp(logn)
    # generic non-normality of the tanh block: rho(M) < 1 but ||M||_2 > 1 (one extra step can amplify the error)
    d, r, c = 12, 8, 0.8
    ustar, W1, W2 = _f1a_planted(d, r, c, 0.9, 0)
    B = _f1a_tbasis(ustar)
    M = (np.eye(d - 1) + B.T @ _f1a_jac(ustar, W1, W2) @ B) / (1 + c)
    rho = np.max(np.abs(np.linalg.eigvals(M)))
    n1 = np.linalg.norm(M, 2)
    assert rho < 0.8 and n1 > 1.05
    _, sv, Vt = np.linalg.svd(M)
    u = _f1a_pi(ustar + 1e-7 * (B @ Vt[0]))
    e0 = np.linalg.norm(u - ustar)
    u = _f1a_pi(u + _f1a_block(u, W1, W2))
    assert abs(np.linalg.norm(u - ustar) / e0 / n1 - 1) < 1e-5  # nonlinear one-step gain = ||M||_2 > 1
    M3 = np.linalg.matrix_power(M, 3)
    _, sv3, Vt3 = np.linalg.svd(M3)
    assert sv3[0] > 1.1 > rho**3 * 2  # ||M^3||_2 = 1.1446 vs rho^3 = 0.492: no decay from P_train = 3 to P_eval = 6
    u = _f1a_pi(ustar + 1e-7 * (B @ Vt3[0]))
    e0 = np.linalg.norm(u - ustar)
    for _ in range(3):
        u = _f1a_pi(u + _f1a_block(u, W1, W2))
    assert abs(np.linalg.norm(u - ustar) / e0 / sv3[0] - 1) < 1e-5


def test_f1a_rounding_bounds():
    # (i) fl(Pi(y)) = (1 + eps_r)(Pi(y) + e): radial error |eps_r| <= (d/2 + 3) u, ANGULAR error |e|_2 <= u sqrt(d),
    #     independent of d and of the summation order (binary32, every operation rounded, recursive summation)
    u32 = 2.0**-24
    rng = np.random.default_rng(0)
    for d in (7, 61, 1024):
        for _ in range(6):
            y = (rng.normal(size=d) * np.exp(rng.uniform(-3, 3, size=d))).astype(np.float32)
            acc = np.float32(0)
            for v in y:
                acc = np.float32(acc + v * v)
            sc = np.float32(np.float32(np.sqrt(np.float32(d))) / np.float32(np.sqrt(acc)))
            out = (sc * y).astype(np.float64)
            y64 = y.astype(np.float64)
            ref = np.sqrt(d) * y64 / np.linalg.norm(y64)
            rad = (out @ ref) / d - 1.0
            assert abs(rad) <= (d / 2 + 3) * u32
            assert np.linalg.norm(out / (1 + rad) - ref) <= u32 * np.sqrt(d) * (1 + 1e-6)
            assert np.max(np.abs(out / (float(sc) * y64) - 1.0)) <= u32  # per-component error of the final multiply only
    # (ii) soft-Snell recursion with every scalar operation rounded to p bits (p = 8 is the (1,8,7) significand):
    #      |fl(W_1) - W_1| <= 4 (P-1) u (Delta + beta (L0 + 1)) + 2 u max|ell|,  L0 = (P-1) log 1/(1-lam0) + log 1/lam0
    def snell_rounded(ell, beta, lam0, p):
        R = lambda x: float(_f1a_rn_bits(x, p))
        m0 = float(min(ell))
        ell = [R(e - m0) for e in ell]
        ll0, l1m, W = R(np.log(lam0)), R(np.log1p(-lam0)), ell[-1]
        for l in range(len(ell) - 2, -1, -1):
            t1, t2 = R(ll0 - R(ell[l] / beta)), R(l1m - R(W / beta))
            W = R(-beta * R(max(t1, t2) + R(np.log1p(R(np.exp(R(-abs(R(t1 - t2)))))))))
        return R(W + m0)

    for p in (8, 12, 24):
        u = 2.0**-p
        worst = 0.0
        for _ in range(250):
            P = int(rng.integers(2, 13))
            beta, lam0 = float(np.exp(rng.uniform(-3, 2))), float(rng.uniform(0.05, 0.9))
            ell = _f1a_rn_bits(rng.uniform(0, 1, size=P) * float(np.exp(rng.uniform(-3, 3))) + 3 * float(rng.normal()), p)
            exact = _f1a_soft_snell(ell, beta, np.log(lam0), np.log1p(-lam0))[0][0]
            Delta = float(ell.max() - ell.min())
            L0 = (P - 1) * np.log(1 / (1 - lam0)) + np.log(1 / lam0)
            bound = 4 * (P - 1) * u * (Delta + beta * (L0 + 1)) + 2 * u * float(np.max(np.abs(ell)))
            worst = max(worst, abs(snell_rounded(ell, beta, lam0, p) - exact) / bound)
        assert 0.05 < worst <= 1.0, (p, worst)


def test_f1a_adversarial_edge_cases():
    rng = np.random.default_rng(11)
    # Pi: scale invariance across 300 orders of magnitude needs the pre-scaled evaluation (naive sum of squares overflows)
    y = rng.normal(size=37)
    ref = _f1a_pi(y)
    for sc in (1e-170, 1e-30, 1.0, 1e30, 1e160):
        assert np.max(np.abs(_f1a_pi_safe(sc * y) - ref)) < 1e-14
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        assert np.all(_f1a_pi(1e160 * y) == 0.0)  # naive sum of squares overflows: SILENT zero vector
        assert not np.all(np.isfinite(_f1a_pi(1e-170 * y)))  # ... and underflows to 0/0
    # exact idempotence / radial annihilation / symmetry of DPi on random and nearly axis-aligned inputs
    for yv in (rng.normal(size=5), np.array([1.0, 1e-9, -1e-9, 0.0, 0.0]), np.array([1e-8, 1.0])):
        assert np.max(np.abs(_f1a_pi(_f1a_pi(yv)) - _f1a_pi(yv))) < 1e-15
        assert np.linalg.norm(_f1a_dpi_apply(yv, yv)) < 1e-12 * np.linalg.norm(yv)
        a, b = rng.normal(size=yv.size), rng.normal(size=yv.size)
        assert abs(a @ _f1a_dpi_apply(yv, b) - b @ _f1a_dpi_apply(yv, a)) < 1e-9 * (1 + abs(a @ _f1a_dpi_apply(yv, b)))
    # adjoint with ill-conditioned weights kappa(W1) in {1, 1e4, 1e8} and non-divisible sizes (d = 7, r = 5)
    d, r, P = 7, 5, 3
    for kap in (1.0, 1e4, 1e8):
        U, _ = np.linalg.qr(rng.normal(size=(r, r)))
        Vq, _ = np.linalg.qr(rng.normal(size=(d, d)))
        W1 = U @ np.diag(np.geomspace(1.0, 1.0 / kap, r)) @ Vq[:, :r].T
        W2 = rng.normal(size=(d, r)) * 0.7
        w, b, tgt, u0 = rng.normal(size=d) * 0.4, 0.1, _f1a_pi(rng.normal(size=d)), _f1a_pi(rng.normal(size=d))
        _, e_fd, e_cs = _f1a_grad_check(_f1a_post_loss, _f1a_post_adjoint, u0, W1, W2, w, b, tgt, 0.37, 0.3, P)
        assert e_fd < 1e-9 and e_cs < 1e-13
        _, e_fd, e_cs = _f1a_grad_check(_f1a_pre_loss, _f1a_pre_adjoint, 0.8 * u0, W1, W2, w, b, tgt, 0.37, 0.3, P)
        assert e_fd < 1e-9 and e_cs < 1e-13
    # rank-deficient block (r = 2 << d): J_T has a (d-3)-dimensional kernel, multiplier exactly 1/(1+c) there
    d, r, c = 9, 2, 0.5
    ustar, W1, W2 = _f1a_planted(d, r, c, 0.9, 5)
    B = _f1a_tbasis(ustar)
    JT = B.T @ _f1a_jac(ustar, W1, W2) @ B
    assert np.linalg.matrix_rank(JT, tol=1e-10) <= r
    ev = np.linalg.eigvals((np.eye(d - 1) + JT) / (1 + c))
    assert np.sum(np.abs(ev - 1 / (1 + c)) < 1e-9) >= d - 1 - r
    # eigenvector condition number up to 1e8: the matrix-Gamma law is still exact, but rho^k is useless as a bound
    for kapV in (1.0, 1e4, 1e8):
        S = np.array([[1.0, 1.0], [0.0, 1.0 / kapV]])
        K = S @ np.diag([-0.3, -0.31]) @ np.linalg.inv(S)
        G = np.eye(2)
        for l in range(8):
            G = ((1.0 + l) * np.eye(2) + K) / (2.0 + l) @ G
        g = _f1a_gamma_gain(1.0, np.array([-0.3, -0.31]), 1.0, 0, 8).real
        if kapV <= 1e4:
            assert np.max(np.abs(G - S @ np.diag(g) @ np.linalg.inv(S))) < 1e-9 * kapV
        assert np.max(np.abs(np.sort(np.linalg.eigvals(G).real) - np.sort(g))) < 1e-6
        Mn = (np.eye(2) + K) / 2.0
        assert np.linalg.norm(np.linalg.matrix_power(Mn, 5), 2) >= np.max(np.abs(np.linalg.eigvals(Mn))) ** 5 - 1e-12
    # halting edge cases: zero gate weights with b = logit(lam0) reproduce the prior (KL = 0); P = 1; huge losses
    d, P, lam0 = 6, 5, 0.3
    us = [_f1a_pi(rng.normal(size=d)) for _ in range(P)]
    tgt = _f1a_pi(rng.normal(size=d))
    L, cache = _f1a_halting_loss(us, np.zeros(d), np.log(lam0 / (1 - lam0)), tgt, 0.7, lam0)
    p0 = np.append(lam0 * (1 - lam0) ** np.arange(P - 1), (1 - lam0) ** (P - 1))
    assert abs(L - p0 @ np.array(cache["ell"])) < 1e-12
    W, logits, q = _f1a_soft_snell([3.3], 0.5, np.log(0.3), np.log(0.7))
    assert W[0] == 3.3 and q[0] == 1.0 and logits.size == 0
    W, logits, q = _f1a_soft_snell([1e6, 0.0, 1e6, -1e6], 1e-3, np.log(0.3), np.log(0.7))  # no overflow in log space
    assert np.all(np.isfinite(W)) and abs(q[3] - 1) < 1e-12 and abs(q.sum() - 1) < 1e-12
    W, logits, q = _f1a_soft_snell([1.0, 1.0, 1.0], 1e-6, np.log(0.3), np.log(0.7))  # ties: q* = p0 for every beta
    assert np.max(np.abs(q - np.array([0.3, 0.21, 0.49]))) < 1e-9


def test_f1a_complexity_table_and_no_regression_guard():
    # closed-form counts == instrumented scalar-loop counts (exactly) on several small shapes
    rng = np.random.default_rng(0)
    for N, r in ((5, 3), (7, 4), (6, 2), (4, 5), (9, 1)):
        W1, W2 = rng.normal(size=(r, N)), rng.normal(size=(N, r))
        u = _f1a_pi(rng.normal(size=N))
        cst = _f1a_cost(N, r)
        cnt = _F1aCounter()
        un, h, s = _f1a_counted_forward(u, W1, W2, cnt)
        assert (cnt.flops, cnt.tanh) == (cst["fwd_flops"], cst["fwd_tanh"])
        assert np.max(np.abs(un - _f1a_pi(u + _f1a_block(u, W1, W2)))) < 1e-13
        ubar = rng.normal(size=N)
        cnt = _F1aCounter()
        out, W1b, W2b = _f1a_counted_adjoint(ubar, un, u, h, s, W1, W2, cnt, params=True)
        assert cnt.flops == cst["adj_full_flops"]
        cnt2 = _F1aCounter()
        _f1a_counted_adjoint(ubar, un, u, h, s, W1, W2, cnt2, params=False)
        assert cnt2.flops == cst["adj_state_flops"]
        ybar = _f1a_dpi_apply(u + _f1a_block(u, W1, W2), ubar)
        ref = ybar + W1.T @ ((1 - h * h) * (W2.T @ ybar))
        assert np.max(np.abs(out - ref)) < 1e-12 and np.max(np.abs(W2b - np.outer(ybar, h))) < 1e-12
        cnt = _F1aCounter()
        v = rng.normal(size=N)
        v -= u * (u @ v) / N
        v /= np.linalg.norm(v)
        _, growth = _f1a_counted_jvp_iter(v, u, 1 - h * h, 0.3, W1, W2, cnt)
        assert cnt.flops == cst["jvp_iter_flops"]
        Jv = W2 @ ((1 - h * h) * (W1 @ v))
        wv = v + Jv
        wv -= u * (u @ wv) / N
        assert abs(growth - np.linalg.norm(wv) / 1.3) < 1e-12
    tab = _f1a_complexity_table()
    assert sorted(tab) == [1024, 2048, 4096, 8192, 16384, 32768]
    t = tab[1024]
    assert t["r"] == 256 and t["fwd_flops"] == 4 * 1024 * 256 + 3 * 1024 - 256 + 1 == 1051393
    assert t["adj_full_flops"] == 2102784 and t["jvp_iter_flops"] == 1055746 and t["gate_flops"] == 2049
    assert t["fwd_workspace_bytes"] == 10240 and t["tape_bytes_per_step"] == 10248 and t["param_bytes"] == 4194304
    for N, row in tab.items():
        assert row["guarded_flops"] <= row["fixed_depth_flops"]  # zero regression by construction, every N
        assert row["use_gate"] and 0.2 < row["halting_saving_fraction"] < 0.3
        assert row["gate_overhead_ratio"] < 2.0e-3 and row["cert_flops"] < 21 * row["fwd_flops"]
        assert row["adj_full_flops"] < 2.01 * row["fwd_flops"]
    assert all(tab[a]["gate_overhead_ratio"] > tab[b]["gate_overhead_ratio"] for a, b in zip(sorted(tab), sorted(tab)[1:]))
    # the guard actually triggers when halting cannot pay: a gate that (almost) never stops early, worst-case r = 1
    P = 8
    q_late = np.append(np.full(P - 1, 1e-4), 1 - (P - 1) * 1e-4)
    for N in (1024, 32768):
        c1 = _f1a_cost(N, 1)
        fixed = P * c1["fwd_flops"]
        halt = _f1a_halting_cost(q_late, c1["fwd_flops"], c1["gate_flops"])
        assert halt > fixed and min(fixed, halt) == fixed
        # break-even: halting pays iff sum_l q_l (l + min(l,P-1) g) < P
        g = c1["gate_flops"] / c1["fwd_flops"]
        q_be = np.zeros(P)
        q_be[5] = 1.0  # always stop at depth 6: 6 (1 + g) < 8  <=>  g < 1/3
        assert (_f1a_halting_cost(q_be, c1["fwd_flops"], c1["gate_flops"]) < fixed) == (6 * (1 + g) < P)


# ====================================================================================================
# PART [f1b]  (merged from scratch/coord-3/f1-pep/test_f1_pep.py)
# ====================================================================================================
"""F1 Part B -- minimax-optimal multi-depth supervision weights (performance-estimation SDP).

Self-contained pytest file (no imports from the scratch directory).  Runtime target <= 8 s.
Closed-form / certificate tests need only numpy; SDP tests skip gracefully without cvxpy + an SDP solver.

Notation (see PART_B.md): Phi is Lam-Lipschitz, u_{l+1} = Phi(u_l), d_l = |u_l - y*|,
a = sum_{j=0}^k Lam^j, b = sum_{j=1}^k Lam^j, sigma_q = sum_{i<q} Lam^{2i}, T = Lam * sigma_q.
"""
import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

_F1B_LAMS = [0.3, 0.5, 0.8, 0.9, 1.0, 1.1, 1.5, 2.5]


# ----------------------------------------------------------------------------------------------
# helpers: closed forms
# ----------------------------------------------------------------------------------------------
def _f1b_geom(Lam, lo, hi, step=1):
    return sum(Lam ** j for j in range(lo, hi + 1, step))


def _f1b_ab(Lam, k):
    return _f1b_geom(Lam, 0, k), _f1b_geom(Lam, 1, k)


def _f1b_three_depth_V(Lam, k):
    """sup d_{P+k}^2 subject to d_{P-2}, d_{P-1}, d_P <= 1  (Theorem B5)."""
    if k % 2 == 0:
        return (1 + 2 * _f1b_geom(Lam, 2, k, 2)) ** 2
    T = _f1b_geom(Lam, 1, k, 2)
    return 1 + 4 * T * T


def _f1b_three_depth_omega(Lam, k):
    """Cancellation-free multipliers on depths (P-2, P-1, P); optimal weights = omega / sum(omega)."""
    if k % 2 == 0:
        a = _f1b_geom(Lam, 0, k, 2)
        b = _f1b_geom(Lam, 2, k, 2)
        return np.array([(a + b) * b, 0.0, (a + b) * a])
    q = (k + 1) // 2
    sg = _f1b_geom(Lam, 0, 2 * q - 2, 2)            # sigma_q
    sgm1 = _f1b_geom(Lam, 2, 2 * q - 2, 2)          # sigma_q - 1 without subtraction
    return np.array([Lam ** 2 * sg * (sg + sgm1), Lam ** (2 * q), sg + 2 * Lam ** 2 * sg * sg])


def _f1b_L_aff(Lam, P, k):
    s = P - 1
    if abs(Lam - 1) < 1e-14:
        return 1 + 2 * k / s
    return 1 + 2 * Lam ** s * (1 - Lam ** k) / (1 - Lam ** s)


def _f1b_terminal_similarity(Lam, P, k, D, eps, theta):
    z = Lam * np.exp(1j * theta)
    return (eps * abs(z ** (P + k) - 1) + D * Lam ** P * abs(z ** k - 1)) / abs(z ** P - 1)


# ----------------------------------------------------------------------------------------------
# helpers: maps and trajectories
# ----------------------------------------------------------------------------------------------
def _f1b_orbit(phi, u0, n):
    pts = [np.asarray(u0, dtype=float)]
    for _ in range(n):
        pts.append(phi(pts[-1]))
    return pts


def _f1b_lip_excess(pts, Lam):
    """max over pairs i<j of |u_{i+1}-u_{j+1}| - Lam |u_i-u_j|  (<= 0 iff the finite configuration is admissible)."""
    worst = -np.inf
    for i in range(len(pts) - 1):
        for j in range(i + 1, len(pts) - 1):
            worst = max(worst, np.linalg.norm(pts[i + 1] - pts[j + 1]) - Lam * np.linalg.norm(pts[i] - pts[j]))
    return worst


def _f1b_random_maps(Lam, dim, rng):
    """A few genuinely different Lam-Lipschitz maps R^dim -> R^dim (linear, ball-projection, abs-fold)."""
    def orth():
        q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        return q
    maps = []
    s = rng.uniform(0.2, 1.0, dim)
    s[0] = 1.0
    A = Lam * orth() @ np.diag(s) @ orth()
    t = rng.standard_normal(dim)
    maps.append(lambda x, A=A, t=t: A @ x + t)
    Q, c, t2 = orth(), rng.standard_normal(dim), rng.standard_normal(dim)
    maps.append(lambda x, Q=Q, c=c, t2=t2: Lam * Q @ ((x - c) / max(1.0, np.linalg.norm(x - c))) + t2)
    Q3, t3 = orth(), 0.3 * rng.standard_normal(dim)
    maps.append(lambda x, Q3=Q3, t3=t3: Lam * Q3 @ np.abs(x) + t3)
    Q4, t4 = orth(), rng.standard_normal(dim)
    maps.append(lambda x, Q4=Q4, t4=t4: Lam * Q4 @ x + t4)            # similarity
    return maps


def _f1b_reflection_orbit(Lam, n):
    """Extremal planar orbit u_1..u_n of Theorem B5: Phi(x) = Lam*M x + t, M a reflection (a similarity of ratio Lam)."""
    c, s = (1 - Lam ** 2) / (1 + Lam ** 2), 2 * Lam / (1 + Lam ** 2)
    f1 = np.array([1.0, Lam]) / math.sqrt(1 + Lam ** 2)
    f2 = np.array([Lam, -1.0]) / math.sqrt(1 + Lam ** 2)
    M = np.outer(f1, f2) + np.outer(f2, f1)
    u1, u2 = np.array([-1.0, 0.0]), np.array([c, s])
    t = u2 - Lam * M @ u1
    return _f1b_orbit(lambda x: Lam * M @ x + t, u1, n - 1), M, t


def _f1b_rn187(x):
    """Round-to-nearest-even to the (1,8,7) format (7 fraction bits), same bit trick as verify/float_formats.py."""
    x32 = np.asarray(x, dtype=np.float32).reshape(-1).copy()
    bits = x32.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32).astype(np.float64).reshape(np.shape(x))


# ----------------------------------------------------------------------------------------------
# W1: two-depth closed form
# ----------------------------------------------------------------------------------------------
def test_f1b_w1_two_depth_bound_holds_on_random_lipschitz_maps():
    rng = np.random.default_rng(1)
    worst = -np.inf
    for Lam in _F1B_LAMS:
        for phi in _f1b_random_maps(Lam, 4, rng):
            for _ in range(3):
                P, k = int(rng.integers(2, 5)), int(rng.integers(1, 6))
                pts = _f1b_orbit(phi, rng.standard_normal(4), P + k)
                assert _f1b_lip_excess(pts, Lam) <= 1e-9 * (1 + max(np.linalg.norm(p) for p in pts))
                ystar = pts[P] + 0.5 * rng.standard_normal(4)
                d = [np.linalg.norm(p - ystar) for p in pts]
                a, b = _f1b_ab(Lam, k)
                worst = max(worst, (d[P + k] - (a * d[P] + b * d[P - 1])) / (1 + d[P + k]))
    assert worst <= 1e-10


def test_f1b_w1_two_depth_tight_affine_and_optimal_split():
    for Lam in _F1B_LAMS:
        for k in range(1, 7):
            a, b = _f1b_ab(Lam, k)
            assert abs(a - b - 1) < 1e-12 * a
            for (dPm1, dP) in [(1.0, 1.0), (0.3, 2.0), (2.0, 0.1)]:
                # 1-D affine map of slope Lam with u_{P-1}, u_P on opposite sides of y* = 0
                c0 = dP - Lam * (-dPm1)
                pts = _f1b_orbit(lambda x: Lam * x + c0, np.array([-dPm1]), k + 1)
                assert abs(pts[1][0] - dP) < 1e-12
                assert abs(abs(pts[-1][0]) - (a * dP + b * dPm1)) <= 1e-10 * (a + b) * max(dP, dPm1)
                assert _f1b_lip_excess(pts, Lam) <= 1e-9 * abs(pts[-1][0])
            # sup{a x + b y : wP x^2 + wQ y^2 <= 1} = sqrt(a^2/wP + b^2/wQ); minimised at wP = a/(a+b) with value a+b
            ws = np.linspace(0.01, 0.99, 981)
            vals = np.sqrt(a * a / ws + b * b / (1 - ws))
            t = a / (a + b)
            assert vals.min() >= (a + b) * (1 - 1e-12)
            assert abs(ws[int(np.argmin(vals))] - t) <= 1e-3 + 1e-9
            assert abs(math.sqrt(a * a / t + b * b / (1 - t)) - (a + b)) < 1e-11 * (a + b)
            # exact sub-optimality factor (E/E*)^2 = 1 + (w - t)^2 / (w (1 - w))
            assert np.allclose(vals ** 2 / (a + b) ** 2, 1 + (ws - t) ** 2 / (ws * (1 - ws)), rtol=1e-11)
            # brute-force the adversary over the feasible ellipse for one weight
            wP = 0.37
            phi_ = np.linspace(0, math.pi / 2, 20001)
            brute = np.max(a * np.cos(phi_) / math.sqrt(wP) + b * np.sin(phi_) / math.sqrt(1 - wP))
            assert abs(brute - math.sqrt(a * a / wP + b * b / (1 - wP))) < 1e-6 * brute


# ----------------------------------------------------------------------------------------------
# W3: three-depth certificates (Theorem B5) and extremal configurations
# ----------------------------------------------------------------------------------------------
def test_f1b_three_depth_k1_certificate_identity():
    rng = np.random.default_rng(2)
    for Lam in _F1B_LAMS + [0.05, 7.0]:
        u1, u2, u3, u4 = rng.standard_normal((4, 5))
        n2 = lambda v: float(v @ v)
        mu = (1 + Lam ** 2) / (2 * Lam ** 2)
        lhs = Lam ** 2 * n2(u1) + Lam ** 2 * n2(u2) + (1 + 2 * Lam ** 2) * n2(u3) - n2(u4)
        sos = Lam ** 2 / 2 * n2(u1 + u3) + n2(u4 - Lam ** 2 * u2 - (1 + Lam ** 2) * u3) / (2 * Lam ** 2)
        slack = 0.5 * (Lam ** 2 * n2(u1 - u3) - n2(u2 - u4)) + mu * (Lam ** 2 * n2(u2 - u3) - n2(u3 - u4))
        assert abs(lhs - sos - slack) <= 1e-10 * (1 + abs(lhs) + sos + abs(slack))


def _f1b_odd_cert_terms(Lam, q, y0, x1, y1, y, z, n2):
    """Both sides of the q >= 2 certificate identity of Theorem B5 (k = 2q - 1)."""
    sg = sum(Lam ** (2 * i) for i in range(q))
    pi_ = Lam ** (2 * q)
    T = Lam * sg
    om = (T * (2 * T - Lam), pi_, 1 - pi_ + T * (2 * T + Lam))
    al = (pi_ + Lam ** 2 * (2 * sg - 1)) / (4 * Lam ** 2 * sg)
    be = sg * (1 + Lam ** 2) / (4 * (sg - 1))
    ga = (1 + Lam ** 2) / (4 * pi_)
    et = (1 + Lam ** 2) / (4 * Lam ** 2)
    lhs = om[0] * n2(y0) + om[1] * n2(x1) + om[2] * n2(y1) - n2(z)
    ry = y - (2 * sg - 1) * y1
    rz = z - pi_ * x1 - sg * (1 + Lam ** 2) * y1
    c1 = Lam ** 2 * sg * (2 * sg - 1) / 2
    c2 = Lam ** 2 * sg * (1 + Lam ** 2) / (4 * (sg - 1) * pi_)
    c3 = 1 / (2 * Lam ** 2 * sg)
    sos = c1 * n2(y0 + y1) + c2 * n2(ry - (sg - 1) / (Lam ** 2 * sg) * rz) + c3 * n2(rz)
    slack = (al * (T ** 2 * n2(y1 - y0) - n2(z - x1)) + be * ((sg - 1) ** 2 * n2(y1 - y0) - n2(y - y1))
             + ga * (pi_ ** 2 / Lam ** 2 * n2(y1 - x1) - n2(z - y)) + et * (Lam ** 2 * n2(y - x1) - n2(z - y1)))
    return lhs, sos, slack, (al, be, ga, et, c1, c2, c3), om


def test_f1b_three_depth_odd_k_certificate_identity_float_and_exact():
    rng = np.random.default_rng(3)
    for Lam in _F1B_LAMS:
        for q in range(2, 8):
            y0, x1, y1, y, z = rng.standard_normal((5, 6))
            lhs, sos, slack, coef, om = _f1b_odd_cert_terms(Lam, q, y0, x1, y1, y, z, lambda v: float(v @ v))
            assert min(coef) > 0 and min(om) > 0
            assert abs(lhs - sos - slack) <= 1e-9 * (1 + abs(lhs) + sos + abs(slack))
            k = 2 * q - 1
            assert abs(sum(om) - _f1b_three_depth_V(Lam, k)) <= 1e-12 * sum(om)
            assert np.allclose(om, _f1b_three_depth_omega(Lam, k), rtol=1e-11)
    # exact rational arithmetic: the identity holds with zero error
    class _V(tuple):
        def __add__(s, o): return _V(a + b for a, b in zip(s, o))
        def __sub__(s, o): return _V(a - b for a, b in zip(s, o))
        def __rmul__(s, c): return _V(c * a for a in s)
    n2 = lambda v: sum(a * a for a in v)
    ints = np.random.default_rng(4).integers(-5, 6, size=(5, 4))
    vecs = [_V(Fraction(int(a)) for a in row) for row in ints]
    for Lam in [Fraction(1, 2), Fraction(4, 5), Fraction(1), Fraction(3, 2), Fraction(7, 3)]:
        for q in [2, 3, 5]:
            lhs, sos, slack, coef, om = _f1b_odd_cert_terms(Lam, q, *vecs, n2)
            assert lhs == sos + slack
            assert min(coef) > 0


def test_f1b_three_depth_extremal_similarity_orbit_attains_bound_for_every_k():
    for Lam in _F1B_LAMS:
        pts, M, t = _f1b_reflection_orbit(Lam, 13)                    # u_1 .. u_13
        assert np.allclose(M @ M, np.eye(2), atol=1e-12)              # reflection => Phi is a similarity
        scale = max(np.linalg.norm(p) for p in pts)
        assert abs(_f1b_lip_excess(pts, Lam)) <= 1e-10 * scale        # all pairs tight, hence admissible
        d = [np.linalg.norm(p) for p in pts]                          # y* = 0
        assert np.allclose(d[:3], 1.0, atol=1e-12)
        assert np.allclose(pts[0], -pts[2], atol=1e-12)
        for k in range(1, 11):
            V = _f1b_three_depth_V(Lam, k)
            assert abs(d[2 + k] ** 2 - V) <= 1e-9 * V                  # one map is extremal for all k
            om = _f1b_three_depth_omega(Lam, k)
            assert abs(om.sum() - V) <= 1e-11 * V and om.min() >= 0
        # the four aggregated consequences used by the odd-k certificate hold (with equality here)
        for q in range(2, 6):
            sg = sum(Lam ** (2 * i) for i in range(q))
            y0, x1, y1, y, z = pts[0], pts[1], pts[2], pts[2 * q], pts[2 * q + 1]
            nrm = np.linalg.norm
            tol = 1e-9 * scale
            assert nrm(z - x1) <= Lam * sg * nrm(y1 - y0) + tol
            assert nrm(y - y1) <= (sg - 1) * nrm(y1 - y0) + tol
            assert nrm(z - y) <= Lam ** (2 * q - 1) * nrm(y1 - x1) + tol
            assert nrm(z - y1) <= Lam * nrm(y - x1) + tol


def test_f1b_three_depth_bound_holds_on_random_lipschitz_maps():
    rng = np.random.default_rng(5)
    worst = -np.inf
    for Lam in _F1B_LAMS:
        for phi in _f1b_random_maps(Lam, 3, rng):
            pts = _f1b_orbit(phi, rng.standard_normal(3), 10)
            for trial in range(3):
                ystar = pts[int(rng.integers(1, 5))] + rng.standard_normal(3) * rng.uniform(0.05, 2)
                d2 = [float((p - ystar) @ (p - ystar)) for p in pts]
                for P in (3, 4):
                    for k in range(1, 7):
                        om = _f1b_three_depth_omega(Lam, k)
                        rhs = om[0] * d2[P - 2] + om[1] * d2[P - 1] + om[2] * d2[P]
                        worst = max(worst, (d2[P + k] - rhs) / (1 + rhs))
    assert worst <= 1e-9


def test_f1b_multi_depth_strictly_beats_two_depth_for_every_lambda():
    """Refutes 'no gain for Lam >= 1': the three-depth optimum is < the two-depth optimum for all Lam > 0."""
    for Lam in np.logspace(-2, 2, 41):
        for k in range(1, 13):
            a, b = _f1b_ab(Lam, k)
            assert _f1b_three_depth_V(Lam, k) < (a + b) ** 2
    lams = np.linspace(0.01, 20, 20000)
    ratio = np.sqrt(1 + 4 * lams ** 2) / (1 + 2 * lams)               # k = 1
    assert ratio.max() < 1 and abs(ratio.min() - 1 / math.sqrt(2)) < 1e-6
    assert abs(lams[int(np.argmin(ratio))] - 0.5) < 2e-3
    assert abs(math.sqrt(_f1b_three_depth_V(1.0, 1)) - math.sqrt(5)) < 1e-12   # Lam = 1: sqrt(5) < 3
    assert abs(math.sqrt(_f1b_three_depth_V(1.5, 1)) - math.sqrt(10)) < 1e-12  # Lam = 1.5: sqrt(10) < 4


def test_f1b_commensurate_first_and_last_depth_only():
    """(P-1) | k: sqrt(V*) = 1 + 2 sum_j Lam^{(P-1) j}; lower bound = 1-D affine orbit, upper bound = stride P-1."""
    rng = np.random.default_rng(6)
    for Lam in _F1B_LAMS:
        for P in range(2, 7):
            s = P - 1
            # 1-D affine orbit with u_1 = -1, u_P = +1 (slope Lam > 0, monotone)
            if abs(Lam - 1) < 1e-14:
                phi = lambda x: x + 2.0 / s
            else:
                xs = (1 + Lam ** s) / (1 - Lam ** s)
                phi = lambda x, xs=xs: xs + Lam * (x - xs)
            pts = _f1b_orbit(phi, np.array([-1.0]), s + 3 * s)
            assert abs(pts[s][0] - 1) < 1e-9
            assert max(abs(p[0]) for p in pts[: s + 1]) <= 1 + 1e-9          # all supervised depths inside the ball
            for kk in range(1, 3 * s + 1):
                val = abs(pts[s + kk][0])
                assert abs(val - _f1b_L_aff(Lam, P, kk)) <= 1e-8 * val
                if kk % s == 0:
                    assert abs(val - (1 + 2 * _f1b_geom(Lam, s, kk, s))) <= 1e-8 * val
        # stride-s two-depth inequality d_{l+qs} <= a_s d_l + b_s d_{l-s} on random maps
        for phi in _f1b_random_maps(Lam, 3, rng):
            pts = _f1b_orbit(phi, rng.standard_normal(3), 12)
            ystar = pts[4] + rng.standard_normal(3)
            d = [np.linalg.norm(p - ystar) for p in pts]
            for s in (1, 2, 3):
                for qq in (1, 2):
                    l = 4
                    bs = _f1b_geom(Lam, s, qq * s, s)
                    assert d[l + qq * s] <= (1 + bs) * d[l] + bs * d[l - s] + 1e-9 * (1 + d[l + qq * s])


# ----------------------------------------------------------------------------------------------
# W2: terminal-only supervision
# ----------------------------------------------------------------------------------------------
def test_f1b_w2_terminal_only_unbounded_without_initial_bound():
    for Lam in _F1B_LAMS:
        k, eps = 2, 1.0
        a, b = _f1b_ab(Lam, k)
        vals = []
        for R in (1e3, 1e6):
            c0 = eps + Lam * R                                        # u_{P-1} = -R, u_P = eps, y* = 0
            pts = _f1b_orbit(lambda x: Lam * x + c0, np.array([-R]), k + 1)
            assert abs(pts[1][0] - eps) <= 1e-9 * R
            vals.append(abs(pts[-1][0]))
            assert abs(vals[-1] - (a * eps + b * R)) <= 1e-9 * vals[-1]
        assert vals[1] > 500 * vals[0]                                # grows linearly in R: sup = infinity


def test_f1b_w2_isometry_makes_bound_D_useless_when_P_does_not_divide_k():
    """Lam >= 1: a rotation of order P about a far centre gives d_0 = d_P = 0 but d_{P+k} = 2 R |sin(pi k / P)|."""
    for (P, k) in [(2, 1), (3, 1), (3, 2), (4, 2), (5, 3), (4, 6)]:
        assert k % P != 0
        th = 2 * math.pi / P
        Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        for R in (1e2, 1e5):
            cen = np.array([R, 0.0])
            pts = _f1b_orbit(lambda x: cen + Rm @ (x - cen), np.zeros(2), P + k)
            assert np.linalg.norm(pts[P]) <= 1e-9 * R                 # u_P = u_0 = y*
            assert abs(np.linalg.norm(pts[P + k]) - 2 * R * abs(math.sin(math.pi * k / P))) <= 1e-9 * R
            assert abs(_f1b_lip_excess(pts, 1.0)) <= 1e-9 * R         # isometry: 1-Lipschitz, hence Lam-Lipschitz for Lam >= 1


def test_f1b_w2_terminal_only_closed_forms_with_bound_D():
    rng = np.random.default_rng(7)
    D, eps = 10.0, 1.0
    for Lam in [0.5, 0.8, 0.9, 1.0, 1.2]:
        # (i) P | k, any Lam: 1-D affine orbit with u_0 = -D, u_P = eps
        for (P, m) in [(2, 1), (2, 2), (3, 1), (4, 2)]:
            k = m * P
            target = eps + (D + eps) * _f1b_geom(Lam ** P, 1, m)
            if abs(Lam - 1) < 1e-14:
                phi = lambda x: x + (D + eps) / P
            else:
                cfix = (eps + Lam ** P * D) / (1 - Lam ** P)
                phi = lambda x, cfix=cfix: cfix + Lam * (x - cfix)
            pts = _f1b_orbit(phi, np.array([-D]), P + k)
            assert abs(pts[P][0] - eps) < 1e-9 * D and abs(abs(pts[P + k][0]) - target) < 1e-9 * target
    for Lam in [0.3, 0.5, 0.8, 0.9]:
        # (ii) P/gcd(P,k) even: planar similarity z -> c + Lam e^{i theta}(z - c) with e^{iP theta}=1, e^{ik theta}=-1
        for (P, k) in [(2, 1), (2, 3), (4, 1), (4, 2), (4, 3), (6, 3), (4, 6), (6, 9)]:
            g = math.gcd(P, k)
            assert (P // g) % 2 == 0
            theta = math.pi / g                                        # P*theta in 2 pi Z, k*theta odd multiple of pi
            zeta = Lam * complex(math.cos(theta), math.sin(theta))
            assert abs(zeta ** P - Lam ** P) < 1e-12 and abs(zeta ** k + Lam ** k) < 1e-12
            s0 = (D + eps) / (zeta ** P - 1)
            cen = -D - s0
            u = [cen + zeta ** l * s0 for l in range(P + k + 1)]
            target = eps + Lam ** P * (1 + Lam ** k) * (D + eps) / (1 - Lam ** P)
            assert abs(u[0] + D) < 1e-9 and abs(u[P] - eps) < 1e-9
            assert abs(abs(u[P + k]) - target) < 1e-9 * target
            assert abs(target - _f1b_terminal_similarity(Lam, P, k, D, eps, theta)) < 1e-9 * target
        # (iii) fixed-point upper bound d_{P+k} <= d_P + Lam^P (1 + Lam^k)(d_0 + d_P)/(1 - Lam^P) for every contraction
        for phi in _f1b_random_maps(Lam, 3, rng):
            for (P, k) in [(2, 1), (3, 1), (3, 2), (4, 3), (5, 2)]:
                pts = _f1b_orbit(phi, 3 * rng.standard_normal(3), P + k)
                ystar = pts[P] + 0.1 * rng.standard_normal(3)
                d = [np.linalg.norm(p - ystar) for p in pts]
                ub = d[P] + Lam ** P * (1 + Lam ** k) * (d[0] + d[P]) / (1 - Lam ** P)
                assert d[P + k] <= ub * (1 + 1e-9)
                # similarity lower-bound formula never exceeds the fixed-point upper bound
                for th in np.linspace(0, 2 * math.pi, 37):
                    assert _f1b_terminal_similarity(Lam, P, k, d[0], d[P], th) <= ub * (1 + 1e-9)
    # (iv) explicit planar similarity realises eps|z^{P+k}-1| + D Lam^P |z^k-1| over |z^P-1| for arbitrary theta
    for (Lam, P, k, theta) in [(0.5, 3, 1, 2.2), (0.8, 3, 2, 4.2), (0.9, 5, 2, 1.27), (1.3, 3, 1, 2.0)]:
        zeta = Lam * complex(math.cos(theta), math.sin(theta))
        R = zeta ** P * (zeta ** k - 1) / (zeta ** P - 1)
        phase = (1 + R) / R
        uP = complex(eps)
        u0 = -D * phase / abs(phase)                                  # aligns (1+R) u_P and -R u_0
        s0 = (uP - u0) / (zeta ** P - 1)
        cen = u0 - s0
        u = [cen + zeta ** l * s0 for l in range(P + k + 1)]
        assert abs(abs(u[0]) - D) < 1e-9 and abs(u[P] - uP) < 1e-9
        assert abs(abs(u[P + k]) - _f1b_terminal_similarity(Lam, P, k, D, eps, theta)) < 1e-9 * abs(u[P + k])


# ----------------------------------------------------------------------------------------------
# W4: sensitivity to an unknown Lipschitz constant, heuristics, low-mantissa rounding
# ----------------------------------------------------------------------------------------------
def test_f1b_w4_minimax_regret_weight_two_depth():
    for k in (1, 2, 3, 5):
        for (lo, hi) in [(0.8, 1.0), (0.9, 1.1), (0.5, 1.5)]:
            tt = lambda L: (lambda a, b: a / (a + b))(*_f1b_ab(L, k))
            m, dlt = (tt(lo) + tt(hi)) / 2, abs(tt(lo) - tt(hi)) / 2
            closed = math.sqrt(1 + dlt ** 2 / (m * (1 - m)))
            lams = np.linspace(lo, hi, 201)
            ws = np.linspace(0.30, 0.95, 6501)
            ts = np.array([tt(L) for L in lams])
            reg = np.sqrt(1 + (ws[None, :] - ts[:, None]) ** 2 / (ws * (1 - ws))[None, :]).max(axis=0)
            j = int(np.argmin(reg))
            assert abs(ws[j] - m) < 2e-4 and -1e-12 <= reg[j] - closed < 1e-4   # grid optimum >= true minimax
            # absolute minimax: E_k(w; Lam) is increasing in Lam, so the bracket's upper end is the worst case
            a_lo, b_lo = _f1b_ab(lo, k)
            a_hi, b_hi = _f1b_ab(hi, k)
            for w in (0.4, 0.6, 0.8):
                assert a_lo ** 2 / w + b_lo ** 2 / (1 - w) < a_hi ** 2 / w + b_hi ** 2 / (1 - w)


def test_f1b_weight_rounding_1_8_7_is_harmless():
    u = 2.0 ** -7
    worst_two, worst_rel = 0.0, 0.0
    for Lam in np.linspace(0.3, 2.5, 23):
        for k in range(1, 9):
            # two-depth: exact regret after rounding both weights to (1,8,7) and renormalising
            a, b = _f1b_ab(Lam, k)
            t = a / (a + b)
            wq = _f1b_rn187(np.array([t, 1 - t]))
            wq = wq / wq.sum()
            reg = math.sqrt(1 + (wq[0] - t) ** 2 / (wq[0] * wq[1]))
            worst_two = max(worst_two, reg - 1)
            assert reg <= math.sqrt(1 + (u / (1 - u)) ** 2) + 1e-15
            # three-depth multipliers evaluated entirely in (1,8,7) arithmetic (round after every operation)
            r = lambda x: float(_f1b_rn187(np.array([x]))[0])
            L = r(Lam)
            L2 = r(L * L)
            if k % 2 == 1:
                q = (k + 1) // 2
                sgm1, p = 0.0, 1.0
                for _ in range(q - 1):
                    p = r(p * L2)
                    sgm1 = r(sgm1 + p)
                sg = r(1.0 + sgm1)
                om_q = np.array([r(r(L2 * sg) * r(sg + sgm1)), r(p * L2), r(sg + r(2 * r(L2 * r(sg * sg))))])
            else:
                bq, p = 0.0, 1.0
                for _ in range(k // 2):
                    p = r(p * L2)
                    bq = r(bq + p)
                aq = r(1.0 + bq)
                om_q = np.array([r(r(aq + bq) * bq), 0.0, r(r(aq + bq) * aq)])
            om = _f1b_three_depth_omega(Lam, k)
            nz = om > 0
            rel = np.max(np.abs(om_q[nz] - om[nz]) / om[nz])
            worst_rel = max(worst_rel, rel)
            assert rel <= (2 * k + 8) * u
            # robustness lemma: E(w~)^2 <= max_l (w_l / w~_l) E(w)^2
            w, wt = om / om.sum(), om_q / om_q.sum()
            infl = math.sqrt(np.max(w[nz] / wt[nz]))
            assert infl <= math.sqrt((1 + (2 * k + 8) * u) / (1 - (2 * k + 8) * u)) + 1e-12
    assert worst_two < 3.1e-5 and worst_rel < 0.1


# ----------------------------------------------------------------------------------------------
# W5: sphere with geodesic distance
# ----------------------------------------------------------------------------------------------
def test_f1b_w5_sphere_latitude_map_realises_two_depth_bound():
    rng = np.random.default_rng(8)
    geo = lambda x, y: 2 * math.asin(min(1.0, np.linalg.norm(x - y) / 2))
    gam = lambda s: np.array([math.cos(s), 0.0, math.sin(s)])
    for Lam in [0.5, 1.0, 1.7]:
        for k in (1, 2, 4):
            a, b = _f1b_ab(Lam, k)
            dPm1, dP = 0.01, 0.02
            c0 = dP + Lam * dPm1                                       # latitude recursion s' = c0 + Lam s, y* at latitude 0
            phi = lambda x, c0=c0: gam(c0 + Lam * math.asin(max(-1.0, min(1.0, x[2]))))
            # Lam-Lipschitz for the geodesic metric on the whole sphere
            X = rng.standard_normal((300, 3))
            X /= np.linalg.norm(X, axis=1, keepdims=True)
            for i in range(0, 300, 2):
                assert geo(phi(X[i]), phi(X[i + 1])) <= Lam * geo(X[i], X[i + 1]) + 1e-9
            pts = _f1b_orbit(phi, gam(-dPm1), k + 1)                    # u_{P-1}, u_P, ..., u_{P+k}
            ystar = gam(0.0)
            assert abs(geo(pts[0], ystar) - dPm1) < 1e-10 and abs(geo(pts[1], ystar) - dP) < 1e-10
            assert abs(geo(pts[-1], ystar) - (a * dP + b * dPm1)) < 1e-9
    # chord / arc comparison used for the small-angle transfer: (sin r / r) rho <= chord <= rho for rho <= 2r < pi
    for r in (0.1, 0.5, 1.2):
        rho = np.linspace(1e-6, 2 * r, 1000)
        chord = 2 * np.sin(rho / 2)
        assert np.all(chord <= rho) and np.all(chord >= math.sin(r) / r * rho - 1e-15)


# ----------------------------------------------------------------------------------------------
# SDP checks (skipped without cvxpy + SDP solver)
# ----------------------------------------------------------------------------------------------
def _f1b_solver():
    try:
        import cvxpy as cp
        inst = cp.installed_solvers()
    except Exception as exc:                                          # missing or broken cvxpy: skip, do not fail
        pytest.skip("cvxpy not usable: %r" % (exc,))
    for name, tol in (("CLARABEL", 2e-5), ("MOSEK", 2e-5), ("SCS", 5e-3)):
        if name in inst:
            return cp, name, tol
    pytest.skip("no SDP solver installed")


def _f1b_sdp(Lam, P, k, w=None, D=None, with_v=False, keep_u0=False):
    """max d_{P+k}^2 over Gram matrices of (u_0..u_{P+k} [, v=Phi(y*)]) with y* = 0.
    w None: sup-norm constraints d_l <= 1 (l = 1..P)  [= min_w E_k(w)^2];  else sum_l w_l d_l^2 <= 1.
    Returns (value or inf, multipliers of the depth constraints)."""
    cp, name, _ = _f1b_solver()
    n = P + k
    N = n + 1 + (1 if with_v else 0)
    G = cp.Variable((N, N), PSD=True)
    sq = lambda i, j: G[i, i] + G[j, j] - 2 * G[i, j]
    first = 0 if (keep_u0 or D is not None) else 1
    cons = [sq(i + 1, j + 1) <= Lam ** 2 * sq(i, j) for i in range(first, n) for j in range(i + 1, n)]
    if with_v:
        cons += [sq(i + 1, n + 1) <= Lam ** 2 * G[i, i] for i in range(first, n)]
    if first == 1:
        cons.append(G[0, :] == 0)
    if w is None:
        depth = [G[l, l] <= 1 for l in range(1, P + 1)]
    else:
        depth = [sum(float(w[l - 1]) * G[l, l] for l in range(1, P + 1)) <= 1]
    cons += depth
    if D is not None:
        cons.append(G[0, 0] <= D ** 2)
    prob = cp.Problem(cp.Maximize(G[n, n]), cons)
    try:
        prob.solve(solver=name)
    except cp.error.SolverError:
        return math.inf, None
    if prob.status not in ("optimal", "optimal_inaccurate"):
        return math.inf, None
    return float(prob.value), np.array([float(c.dual_value) for c in depth])


def _f1b_joint_dual(Lam, P, k):
    """min sum(omega) s.t. diag(omega) + sum lam_ij (A_{i+1,j+1} - Lam^2 A_ij) - e_n e_n^T >= 0 (points u_1..u_n)."""
    cp, name, _ = _f1b_solver()
    n = P + k
    pairs = [(i, j) for i in range(n - 1) for j in range(i + 1, n - 1)]     # 0-based points u_1..u_n
    om = cp.Variable(P, nonneg=True)
    lam = cp.Variable(len(pairs), nonneg=True)
    S = np.zeros((n, n))
    S[n - 1, n - 1] = -1
    expr = S + cp.diag(cp.hstack([om, np.zeros(k)]))
    for t, (i, j) in enumerate(pairs):
        e1 = np.zeros(n); e1[i + 1] = 1; e1[j + 1] = -1
        e0 = np.zeros(n); e0[i] = 1; e0[j] = -1
        expr = expr + lam[t] * (np.outer(e1, e1) - Lam ** 2 * np.outer(e0, e0))
    prob = cp.Problem(cp.Minimize(cp.sum(om)), [(expr + expr.T) / 2 >> 0])
    prob.solve(solver=name)
    return float(prob.value), np.array(om.value)


def test_f1b_sdp_supnorm_value_matches_proven_closed_forms():
    _, _, tol = _f1b_solver()
    for Lam in (0.5, 1.0, 1.5):
        for (P, k) in [(2, 1), (2, 3), (3, 1), (3, 2), (3, 3), (4, 3)]:
            V, om = _f1b_sdp(Lam, P, k)
            if P == 2:
                a, b = _f1b_ab(Lam, k)
                ref = (a + b) ** 2
            elif P == 3:
                ref = _f1b_three_depth_V(Lam, k)
            else:
                ref = (1 + 2 * _f1b_geom(Lam, P - 1, k, P - 1)) ** 2
            assert abs(V - ref) <= tol * ref, (Lam, P, k, V, ref)
            assert abs(om.sum() - V) <= 10 * tol * ref               # sum of multipliers = optimal value
            if P == 3:
                assert np.allclose(om, _f1b_three_depth_omega(Lam, k), atol=300 * tol * ref)


def test_f1b_sdp_joint_weight_design_dual_equals_supnorm_primal():
    _, _, tol = _f1b_solver()
    for (Lam, P, k) in [(0.8, 3, 1), (1.0, 4, 1), (1.5, 2, 2)]:
        Vp, _ = _f1b_sdp(Lam, P, k)
        Vd, om = _f1b_joint_dual(Lam, P, k)
        assert abs(Vp - Vd) <= 5 * tol * Vp
        # the weights w = omega / sum(omega) certify E_k(w)^2 = V*:
        Vw, _ = _f1b_sdp(Lam, P, k, w=om / om.sum())
        assert abs(Vw - Vp) <= 20 * tol * Vp


def test_f1b_sdp_weighted_adversary_matches_two_depth_formula_and_heuristics():
    _, _, tol = _f1b_solver()
    for (Lam, k, wP) in [(0.8, 2, 0.7), (1.0, 3, 0.5), (1.5, 1, 0.9)]:
        a, b = _f1b_ab(Lam, k)
        V, _ = _f1b_sdp(Lam, 2, k, w=[1 - wP, wP])
        assert abs(V - (a * a / wP + b * b / (1 - wP))) <= tol * V
    for Lam in (0.5, 1.0, 1.5):
        P, k = 3, 1
        Vopt = _f1b_three_depth_V(Lam, k)
        a, b = _f1b_ab(Lam, k)
        Vu, _ = _f1b_sdp(Lam, P, k, w=np.ones(P) / P)
        Vl, _ = _f1b_sdp(Lam, P, k, w=np.arange(1, P + 1) / (P * (P + 1) / 2))
        for Vh in (Vu, Vl):
            assert Vopt * (1 - tol) <= Vh <= P * (P + 1) / 2 * Vopt * (1 + tol)
        assert Vu < (a + b) ** 2 and Vl < (a + b) ** 2               # both heuristics beat the best two-depth weighting


def test_f1b_sdp_image_of_target_is_redundant_and_u0_is_irrelevant():
    _, _, tol = _f1b_solver()
    for (Lam, P, k) in [(0.5, 3, 1), (1.1, 3, 2)]:
        V, _ = _f1b_sdp(Lam, P, k)
        Vv, _ = _f1b_sdp(Lam, P, k, with_v=True, keep_u0=True)
        V0, _ = _f1b_sdp(Lam, P, k, keep_u0=True)
        assert abs(V - Vv) <= 5 * tol * V and abs(V - V0) <= 5 * tol * V


def test_f1b_sdp_four_depths_beat_three_beat_two():
    _, _, tol = _f1b_solver()
    for Lam in (0.5, 1.0, 1.5):
        for k in (1, 2):
            V4, om = _f1b_sdp(Lam, 4, k)
            a, b = _f1b_ab(Lam, k)
            V3 = _f1b_three_depth_V(Lam, k)
            assert _f1b_L_aff(Lam, 4, k) ** 2 * (1 - tol) <= V4 < V3 * (1 - 1e-3) < (a + b) ** 2
            assert om.min() > 1e-3 * om.max()                         # all four depths carry weight


def test_f1b_sdp_gcd_reduction_conjecture_instances():
    """NUMERICAL evidence for V*(Lam,P,k) = V*(Lam^g, 1+(P-1)/g, k/g), g = gcd(P-1,k)  ('<=' is proven)."""
    _, _, tol = _f1b_solver()
    for Lam in (0.5, 1.0, 1.5):
        V, om = _f1b_sdp(Lam, 5, 2)
        ref = _f1b_three_depth_V(Lam ** 2, 1)
        assert abs(V - ref) <= 5 * tol * ref
        assert max(om[1], om[3]) <= 1e-3 * om.max()                   # depths 2 and 4 get no weight


def test_f1b_sdp_terminal_only_with_bound_D():
    _, _, tol = _f1b_solver()
    D = 10.0
    w = lambda P: np.eye(P)[-1]
    # proven closed forms
    V, _ = _f1b_sdp(0.5, 4, 1, w=w(4), D=D)
    assert abs(math.sqrt(V) - (1 + 0.5 ** 4 * 1.5 * 11 / (1 - 0.5 ** 4))) <= 50 * tol * math.sqrt(V)
    V, _ = _f1b_sdp(1.0, 2, 2, w=w(2), D=D)
    assert abs(math.sqrt(V) - 12.0) <= 50 * tol * 12
    # P/gcd odd: numerical agreement with the similarity formula (conjectured exact; lower bound proven)
    V, _ = _f1b_sdp(0.5, 3, 1, w=w(3), D=D)
    ths = np.linspace(0, 2 * math.pi, 200001)
    z = 0.5 * np.exp(1j * ths)
    sim = np.max((np.abs(z ** 4 - 1) + D * 0.5 ** 3 * np.abs(z - 1)) / np.abs(z ** 3 - 1))
    assert sim <= math.sqrt(V) * (1 + 50 * tol)
    assert abs(math.sqrt(V) - sim) <= 50 * tol * sim
    pos_slope = 1 + 0.5 ** 3 * (1 - 0.5) * 11 / (1 - 0.5 ** 3)
    assert math.sqrt(V) > 1.5 * pos_slope                             # 1-D monotone orbits are far from worst


# ====================================================================================================
# PART [f1fp]  (merged from scratch/coord-3/fp/test_fp_f1.py)
# ====================================================================================================
"""Floating-point bounds for F1: P7 (RMS projection), P8 (inexact fixed-point iteration with rounded state),
P9 (halting quantities: survival, KL to a geometric prior, soft Snell recursion).
Self-contained; every asserted bound is derived in FP_F1.md.  u = 2^-8 for (1,8,7).
"""
import os
import sys
from math import ceil, log2

import mpmath as mp
import numpy as np
from hypothesis import given, settings, strategies as st

_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_d, "verify", "float_formats.py")):
    _d = os.path.dirname(_d)
sys.path.insert(0, os.path.join(_d, "verify"))
from float_formats import rn_1_8_7, sr_1_8_7  # noqa: E402

_F1FP_U7, _F1FP_U32, _F1FP_U64 = 2.0 ** -8, 2.0 ** -24, 2.0 ** -53


def _f1fp_gam(a, u):
    return a * u / (1 - a * u) if a * u < 1 else float("inf")


class _F1fpFmt:
    """b64 / b32 : IEEE.  f7 : every op is rn_1_8_7(binary32 op) on F_7 operands.  cf: exp/log1p accuracy in units of u."""

    def __init__(self, name):
        self.name = name
        self.u, self.dt, self.cf = {"b64": (_F1FP_U64, np.float64, 2), "b32": (_F1FP_U32, np.float32, 4),
                                    "f7": (_F1FP_U7, np.float32, 1)}[name]

    def R(self, x):
        return rn_1_8_7(np.asarray(x, dtype=np.float32)) if self.name == "f7" else np.asarray(x, dtype=self.dt)

    def add(self, a, b):
        return self.R(self.R(a) + self.R(b))

    def sub(self, a, b):
        return self.R(self.R(a) - self.R(b))

    def mul(self, a, b):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return self.R(self.R(a) * self.R(b))

    def div(self, a, b):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            return self.R(self.R(a) / self.R(b))

    def sqrt(self, a):
        return self.R(np.sqrt(self.R(a)))

    def exp(self, a):
        with np.errstate(over="ignore", under="ignore"):
            return self.R(np.exp(self.R(a)))

    def log(self, a):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.R(np.log(self.R(a)))

    def log1p(self, a):
        return self.R(np.log1p(self.R(a)))

    def gamma(self, n):
        return _f1fp_gam(n, self.u)

    def rsum(self, x):
        x = self.R(x)
        acc = x[..., 0].copy()
        for k in range(1, x.shape[-1]):
            acc = self.R(acc + x[..., k])
        return acc

    def psum(self, x):
        x = self.R(x)
        while x.shape[-1] > 1:
            n = x.shape[-1]
            h = n // 2
            s = self.R(x[..., 0:2 * h:2] + x[..., 1:2 * h:2])
            x = np.concatenate([s, x[..., 2 * h:]], axis=-1) if n % 2 else s
        return x[..., 0]


_F1FP_FMTS = {k: _F1fpFmt(k) for k in ("b64", "b32", "f7")}


# ================================================================================================ P7
def _f1fp_proj_pure(fmt, x, pairwise):
    d = x.shape[-1]
    s = (fmt.psum if pairwise else fmt.rsum)(fmt.mul(x, x))
    rho = fmt.sqrt(fmt.div(s, fmt.R(np.array(d, dtype=fmt.dt))))
    return fmt.div(x, rho[..., None])


def _f1fp_proj_engine7(x7, pairwise):
    """(1,8,7) operands, binary32 accumulation (squares of F_7 numbers are exact in binary32), result stored in F_7."""
    b32 = _F1FP_FMTS["b32"]
    d = x7.shape[-1]
    s = (b32.psum if pairwise else b32.rsum)(x7.astype(np.float32) * x7.astype(np.float32))
    return rn_1_8_7(x7 / np.sqrt(s / np.float32(d))[..., None])


def _f1fp_proj_ref(x):
    x = x.astype(np.longdouble)
    s = np.sum(np.sort(x * x, axis=-1), axis=-1)
    return (x / np.sqrt(s / x.shape[-1])[..., None]).astype(np.float64)


def _f1fp_proj_bound(name, d, pairwise):
    if name == "e7":
        n_s = ceil(log2(d)) if pairwise else d - 1
        return _F1FP_U7 + _f1fp_gam((n_s + 1) / 2 + 2, _F1FP_U32) * (1 + _F1FP_U7)
    fmt = _F1FP_FMTS[name]
    n_s = (1 + ceil(log2(d))) if pairwise else d
    d_exact = float(fmt.R(np.array(d, dtype=fmt.dt))) == d
    return fmt.gamma((n_s + 1 + (0 if d_exact else 1)) / 2 + 2)


def test_f1fp_p7_projection_componentwise_bound():
    rng = np.random.default_rng(1)
    for d in (64, 777, 1024, 4096):
        x0 = np.concatenate([rng.normal(0, 1, (3, d)), rng.normal(0, 1e-3, (1, d)),
                             np.where(rng.uniform(size=(2, d)) < 2.0 / d, 100.0, 1.0) * rng.normal(0, 1, (2, d))])
        for name in ("b64", "b32", "f7", "e7"):
            for pw in (False, True):
                if pw is False and d > 1024 and name != "e7":
                    continue
                bound = _f1fp_proj_bound(name, d, pw)
                if not np.isfinite(bound):
                    continue
                if name == "e7":
                    x = rn_1_8_7(x0.astype(np.float32))
                    y = _f1fp_proj_engine7(x, pw).astype(np.float64)
                else:
                    fmt = _F1FP_FMTS[name]
                    x = fmt.R(x0).astype(fmt.dt)
                    y = _f1fp_proj_pure(fmt, x, pw).astype(np.float64)
                yr = _f1fp_proj_ref(x)
                slack = 4e-19 if name == "b64" else 0.0                     # longdouble reference accuracy
                assert np.all(np.abs(y - yr) <= (bound + slack) * np.abs(yr)), (d, name, pw)
                # consequences: l2 error <= bound*sqrt(d);  | ||y||/sqrt(d) - 1 | <= bound
                assert np.all(np.linalg.norm(y - yr, axis=-1) <= (bound + slack) * np.sqrt(d) * (1 + 1e-12))
                assert np.all(np.abs(np.linalg.norm(y, axis=-1) / np.sqrt(d) - 1) <= bound + 1e-12)
    # d = 32768: engine model, binary32 recursive accumulation: c = 1 + gamma32_{d/2+2}(1+u)/u <= 1.26
    d = 32768
    x = rn_1_8_7(rng.normal(0, 1, (1, d)).astype(np.float32))
    y = _f1fp_proj_engine7(x, False).astype(np.float64)
    b = _f1fp_proj_bound("e7", d, False)
    assert 1.0 < b / _F1FP_U7 < 1.26 and np.all(np.abs(y - _f1fp_proj_ref(x)) <= b * np.abs(_f1fp_proj_ref(x)))
    assert np.linalg.norm(y - _f1fp_proj_ref(x)) <= 0.75 * _F1FP_U7 * np.sqrt(d)      # typical: ~0.6 u sqrt(d)


def test_f1fp_p7_failing_inputs_pure_187_accumulation_and_exponent_range():
    f7, b32 = _F1FP_FMTS["f7"], _F1FP_FMTS["b32"]
    # pure (1,8,7) recursive accumulation of ||x||^2 saturates at 2^8: d = 1024, x = ones -> Pi(x) = 2*ones
    x = np.ones((1, 1024), dtype=np.float32)
    assert float(f7.rsum(f7.mul(x, x))[0]) == 256.0
    assert float(_f1fp_proj_pure(f7, x, False)[0, 0]) == 2.0                 # exact answer is 1.0
    assert float(_f1fp_proj_pure(f7, x, True)[0, 0]) == 1.0 == float(_f1fp_proj_engine7(x, False)[0, 0])
    # 8-bit exponent range: ||x||^2 overflows for |x_i| ~ 1e20 and underflows for |x_i| ~ 1e-25 (both formats)
    for fmt in (f7, b32):
        big = fmt.R(np.full((1, 64), 1e20)).astype(fmt.dt)
        tiny = fmt.R(np.full((1, 64), 1e-25)).astype(fmt.dt)
        assert float(_f1fp_proj_pure(fmt, big, True)[0, 0]) == 0.0           # x / inf
        assert not np.isfinite(_f1fp_proj_pure(fmt, tiny, True)[0, 0])       # x / 0
        for xx in (big, tiny):                                               # exact power-of-two prescaling fixes both
            _, ex = np.frexp(np.float64(np.max(np.abs(xx))))
            ys = _f1fp_proj_pure(fmt, fmt.R(np.ldexp(xx.astype(np.float64), -int(ex))), True)
            assert abs(float(ys[0, 0]) - 1.0) <= fmt.gamma(6)
    assert np.isinf(rn_1_8_7(np.float32((2 - 2.0 ** -8) * 2.0 ** 127)))      # overflow threshold of ||x||^2


# ================================================================================================ P8
def _f1fp_T(x, v, beta):
    w = x + beta * v
    return w * (np.sqrt(w.shape[-1]) / np.sqrt(np.dot(w, w)))


def _f1fp_iterate(d, gamma, mode, n_iter, theta0, seed):
    r = np.random.default_rng(seed)
    v = r.normal(size=d)
    v *= np.sqrt(d) / np.linalg.norm(v)
    xi = r.normal(size=d)
    xi -= xi.dot(v) / d * v
    xi *= np.sqrt(d) / np.linalg.norm(xi)
    beta = 1.0 / gamma - 1.0
    srng = np.random.default_rng(seed + 1)
    store = {"b64": lambda y: y, "b32": lambda y: y.astype(np.float32).astype(np.float64),
             "f7rn": lambda y: rn_1_8_7(y.astype(np.float32)).astype(np.float64),
             "f7sr": lambda y: sr_1_8_7(y.astype(np.float32), srng).astype(np.float64)}[mode]
    u = {"b64": 0.0, "b32": _F1FP_U32, "f7rn": _F1FP_U7, "f7sr": 2 * _F1FP_U7}[mode]
    eta64 = _f1fp_gam(d / 2 + 5.5, _F1FP_U64) * np.sqrt(d)                    # binary64 evaluation of T, any summation order
    eta = eta64 if mode == "b64" else u * (np.sqrt(d) + eta64) + eta64
    x = store(np.cos(theta0) * v + np.sin(theta0) * xi)
    sd = np.sqrt(d)
    e = [np.linalg.norm(x - v)]
    ang = [np.arccos(min(1.0, x.dot(v) / (np.linalg.norm(x) * sd)))]
    seen = {x.tobytes(): 0}
    cycle = None
    pert2 = 0.0
    for l in range(1, n_iter + 1):
        y = _f1fp_T(x, v, beta)
        x = store(y)
        pert2 += float(np.sum((x - y) ** 2))
        e.append(np.linalg.norm(x - v))
        ang.append(np.arccos(min(1.0, x.dot(v) / (np.linalg.norm(x) * sd))))
        if mode != "f7sr" and cycle is None:
            key = x.tobytes()
            if key in seen:
                cycle = (l - seen[key], l)
            else:
                seen[key] = l
        if cycle is not None and l >= cycle[1] + 2 * cycle[0] + 2:
            break
    e = np.array(e)
    nu0 = 1 - u - _f1fp_gam(d / 2 + 5.5, _F1FP_U64)
    g_eff = gamma / (nu0 * np.cos(max(ang) / 2))                              # Lipschitz constant on the visited region
    return {"e": e, "eta": eta, "g_eff": g_eff, "cycle": cycle, "sd": sd, "sigma2": pert2 / (len(e) - 1)}


def _f1fp_assert_theorem(r):
    e, eta, g = r["e"], r["eta"], r["g_eff"]
    assert np.all(e[1:] <= g * e[:-1] + eta * (1 + 1e-9))                      # one-step inequality
    if g < 1:
        l = np.arange(len(e))
        assert np.all(e <= (g ** l * e[0] + eta * (1 - g ** l) / (1 - g)) * (1 + 1e-9))   # gamma^l e0 + eta/(1-gamma) floor


def test_f1fp_p8_state_rounding_perturbation_constant():
    rng = np.random.default_rng(0)
    for d in (64, 1024, 32768):
        y = rng.normal(size=(4, d))
        y *= np.sqrt(d) / np.linalg.norm(y, axis=1, keepdims=True)
        e_rn = np.linalg.norm(rn_1_8_7(y.astype(np.float32)).astype(np.float64) - y, axis=1) / np.sqrt(d)
        e_sr = np.linalg.norm(sr_1_8_7(y.astype(np.float32), rng).astype(np.float64) - y, axis=1) / np.sqrt(d)
        assert np.all(e_rn <= _F1FP_U7) and np.all(e_rn > 0.3 * _F1FP_U7)      # eta = c u sqrt(d): c <= 1 proven, ~0.43 typical
        assert np.all(e_sr <= 2 * _F1FP_U7) and np.all(e_sr > 0.45 * _F1FP_U7) # SR: c <= 2 proven, ~0.60 typical (sqrt(2) x RN)


def test_f1fp_p8_floor_theorem_rn_and_tightness():
    d = 64
    for gamma, theta0 in ((0.5, 0.3), (0.9, 0.3), (0.9, 1e-3), (0.5, 1e-3)):
        r = _f1fp_iterate(d, gamma, "f7rn", 400, theta0, 7)
        _f1fp_assert_theorem(r)
        assert r["g_eff"] < 1 and r["cycle"] is not None and r["cycle"][0] == 1          # RN stalls (fixed point of rn o T)
        floor_rig = r["eta"] / (1 - r["g_eff"])
        floor_nom = r["eta"] / (1 - gamma)
        assert r["e"][-1] <= floor_rig                                                    # never strictly above the floor
        if theta0 == 0.3:
            assert r["e"][-1] >= 0.25 * floor_nom                                         # ... but at a constant fraction of it
    # binary32 state, gamma up to 0.999 (1/(1-gamma) = 1e3 << 1/u32)
    for gamma in (0.9, 0.99, 0.999):
        r = _f1fp_iterate(d, gamma, "b32", int(30 / (1 - gamma)), 1e-3, 7)
        _f1fp_assert_theorem(r)
        assert r["g_eff"] < 1 and 0.2 * r["eta"] / (1 - gamma) <= r["e"][-1] <= r["eta"] / (1 - r["g_eff"])
    # binary64, effective condition number 1/(1-gamma) = 1e8: bound holds along 3000 steps; floor 1e8 * eta
    r = _f1fp_iterate(d, 1 - 1e-8, "b64", 3000, 1e-6, 7)
    _f1fp_assert_theorem(r)
    assert r["g_eff"] < 1 and 1e7 * r["eta"] < r["eta"] / (1 - r["g_eff"]) < 2e8 * r["eta"]
    r0 = _f1fp_iterate(d, 1 - 1e-8, "b64", 3000, 0.0, 7)                                   # started AT the fixed point
    _f1fp_assert_theorem(r0)
    assert np.all(r0["e"] <= np.arange(len(r0["e"])) * r0["eta"] + r0["e"][0] + 1e-300)    # drift <= l * eta


def test_f1fp_p8_vacuous_regime_rn_stalls_far_from_fixed_point():
    d = 64
    # 1/(1-gamma) >= 1/u : eta/(1-gamma) exceeds the diameter of the sphere; RN stalls wherever it is
    r = _f1fp_iterate(d, 0.999, "f7rn", 2000, 0.3, 7)
    _f1fp_assert_theorem(r)                                                    # one-step inequality still true
    assert r["cycle"] is not None and r["cycle"][0] == 1 and r["e"][-1] > 0.25 * r["sd"]
    assert r["eta"] / (1 - 0.999) > 2 * r["sd"]
    for mode in ("f7rn", "b32"):                                               # condition number 1e8: no movement at all
        r = _f1fp_iterate(d, 1 - 1e-8, mode, 5, 1e-3, 7)
        assert r["cycle"] == (1, 1) and r["e"][-1] == r["e"][0]
    # gamma = 0.99 in (1,8,7): hypotheses of the floor theorem cannot be met (g_eff >= 1 from theta0 = 0.3) ...
    r = _f1fp_iterate(d, 0.99, "f7rn", 2000, 0.3, 7)
    _f1fp_assert_theorem(r)
    assert r["g_eff"] >= 1 and r["cycle"] is not None
    assert 0.1 * _F1FP_U7 / 0.01 * r["sd"] < r["e"][-1] < _F1FP_U7 / 0.01 * r["sd"]        # ... yet it stalls at ~0.4 u/(1-gamma)


def test_f1fp_p8_stochastic_rounding_changes_the_floor():
    d = 64
    # rigorous mean-square bound  E e^2 <= sigma^2/(1-g^2), sigma^2 <= u^2 d  (hypotheses hold for gamma in {0.5, 0.9})
    for gamma in (0.5, 0.9):
        tails = []
        for seed in (100, 101, 102):
            r = _f1fp_iterate(d, gamma, "f7sr", 600, 0.05, seed)
            _f1fp_assert_theorem(r)                                            # worst case (eta = 2u sqrt(d)) also holds
            assert r["g_eff"] < 1 and r["cycle"] is None
            assert r["sigma2"] <= _F1FP_U7 ** 2 * d
            tails.append(np.mean(r["e"][200:] ** 2))
        assert np.mean(tails) <= _F1FP_U7 ** 2 * d / (1 - r["g_eff"] ** 2)
    # gamma = 0.99: SR floor is ~10x below the RN stall distance
    rn = _f1fp_iterate(d, 0.99, "f7rn", 3000, 0.3, 7)
    sr = _f1fp_iterate(d, 0.99, "f7sr", 3000, 0.3, 7)
    assert np.sqrt(np.mean(sr["e"][-500:] ** 2)) < 0.2 * rn["e"][-1]
    # gamma = 0.9999 (1/(1-gamma) = 1e4 >> 1/u = 256): RN is frozen at its start, SR still converges in the mean
    rn = _f1fp_iterate(d, 0.9999, "f7rn", 2000, 0.3, 7)
    sr = _f1fp_iterate(d, 0.9999, "f7sr", 30000, 0.3, 7)
    assert rn["e"][-1] > 0.95 * rn["e"][0] and np.sqrt(np.mean(sr["e"][-2000:] ** 2)) < 0.35 * sr["e"][0]


# ================================================================================================ P9
def _f1fp_sig_neg(fmt, a):
    return fmt.div(fmt.dt(1), fmt.add(fmt.dt(1), fmt.exp(a)))


def _f1fp_softplus(fmt, a):
    return fmt.add(np.maximum(a, fmt.dt(0)), fmt.log1p(fmt.exp(-np.abs(a))))


def _f1fp_surv_direct(fmt, a):
    f = fmt.sub(fmt.dt(1), fmt.div(fmt.dt(1), fmt.add(fmt.dt(1), fmt.exp(-a))))
    S = f[:, 0]
    for j in range(1, a.shape[1]):
        S = fmt.mul(S, f[:, j])
    return S


def _f1fp_surv_prod(fmt, a):
    f = _f1fp_sig_neg(fmt, a)
    S = f[:, 0]
    for j in range(1, a.shape[1]):
        S = fmt.mul(S, f[:, j])
    return S


def _f1fp_logsurv_mp(arow):
    mp.mp.dps = 40
    return -mp.fsum(mp.log1p(mp.exp(mp.mpf(float(v)))) for v in arow)


def test_f1fp_p9_survival_direct_product_fails_stable_forms_bounded():
    # failing inputs for S = prod(1 - sigmoid(a)): 1 - fl(sigmoid(a)) == 0 once e^-a < u/2-ish
    for name, a_bad in (("f7", 7.0), ("b32", 18.0), ("b64", 40.0)):
        fmt = _F1FP_FMTS[name]
        a = fmt.R(np.array([[a_bad]])).astype(fmt.dt)
        assert float(_f1fp_surv_direct(fmt, a)[0]) == 0.0
        ex = mp.exp(_f1fp_logsurv_mp([a_bad]))
        assert abs(mp.mpf(float(_f1fp_surv_prod(fmt, a)[0])) - ex) / ex <= fmt.gamma(fmt.cf + 2)
    mp.mp.dps = 40
    for av in (-40, -3.3, 0, 0.7, 12, 40):                                    # log(1 - sigmoid(a)) == -softplus(a)
        s = 1 / (1 + mp.exp(-mp.mpf(av)))
        assert abs(mp.log(1 - s) + mp.log1p(mp.exp(mp.mpf(av)))) < mp.mpf(10) ** -20 * (1 + abs(av))
    rng = np.random.default_rng(3)
    for name, fmt in _F1FP_FMTS.items():
        for P in (3, 8, 48):
            for lo, hi in ((-40, 40), (-5, 5), (-0.3, 0.3)):
                a = fmt.R(rng.uniform(lo, hi, (30, P))).astype(fmt.dt)
                Sp = _f1fp_surv_prod(fmt, a).astype(np.float64)
                Ls = (-fmt.rsum(_f1fp_softplus(fmt, a))).astype(np.float64)
                for i in range(a.shape[0]):
                    Lx = _f1fp_logsurv_mp(a[i])
                    # log-domain: relative error of log S  <= gamma_{2 cf + P}
                    assert abs(mp.mpf(float(Ls[i])) - Lx) <= fmt.gamma(2 * fmt.cf + P) * abs(Lx)
                    # product of sigma(-a_j): relative error of S <= gamma_{P(cf+3)-1}   (barring underflow of S)
                    Sx = mp.exp(Lx)
                    if Sx > mp.mpf(2) ** (-120 if name != "b64" else -1000) and np.isfinite(fmt.gamma(P * (fmt.cf + 3) - 1)):
                        assert abs(mp.mpf(float(Sp[i])) - Sx) <= fmt.gamma(P * (fmt.cf + 3) - 1) * Sx


def _f1fp_kl_hazard(fmt, a, rho):
    Lr, L1r = -fmt.log(rho), -fmt.log1p(-rho)
    lam = fmt.div(fmt.dt(1), fmt.add(fmt.dt(1), fmt.exp(-a)))
    mu = _f1fp_sig_neg(fmt, a)
    kl = fmt.add(fmt.mul(lam, fmt.sub(Lr, _f1fp_softplus(fmt, -a))), fmt.mul(mu, fmt.sub(L1r, _f1fp_softplus(fmt, a))))
    tot, S = kl[:, 0], mu[:, 0]
    for l in range(1, a.shape[1]):
        tot = fmt.add(tot, fmt.mul(S, kl[:, l]))
        S = fmt.mul(S, mu[:, l])
    return tot


def _f1fp_kl_naive(fmt, a, rho):
    lam = fmt.div(fmt.dt(1), fmt.add(fmt.dt(1), fmt.exp(-a)))
    Tn, Pm1 = a.shape
    S, Sp, tot = np.ones(Tn, dtype=fmt.dt), fmt.dt(1), np.zeros(Tn, dtype=fmt.dt)
    with np.errstate(all="ignore"):
        for l in range(Pm1 + 1):
            q, p = (fmt.mul(S, lam[:, l]), fmt.mul(Sp, rho)) if l < Pm1 else (S, Sp)
            tot = fmt.add(tot, fmt.mul(q, fmt.log(fmt.div(q, p))))
            if l < Pm1:
                S, Sp = fmt.mul(S, fmt.sub(fmt.dt(1), lam[:, l])), fmt.mul(Sp, fmt.sub(fmt.dt(1), rho))
    return tot


def _f1fp_kl_ref(arow, rho):
    mp.mp.dps = 40
    rho = mp.mpf(float(rho))
    S, kl, hce = mp.mpf(1), mp.mpf(0), mp.mpf(0)
    for v in arow:
        v = mp.mpf(float(v))
        lam, mu = 1 / (1 + mp.exp(-v)), 1 / (1 + mp.exp(v))
        llam, lmu = -mp.log1p(mp.exp(-v)), -mp.log1p(mp.exp(v))
        kl += S * (lam * (llam - mp.log(rho)) + mu * (lmu - mp.log1p(-rho)))
        hce += S * (lam * (-llam - mp.log(rho)) + mu * (-lmu - mp.log1p(-rho)))      # H(q) + CE(q, prior)
        S *= mu
    return kl, hce


def test_f1fp_p9_kl_to_geometric_prior_hazard_form_bound():
    rng = np.random.default_rng(5)
    for name, fmt in _F1FP_FMTS.items():
        for P in (3, 8):
            c = (P + 1) * fmt.cf + 4 * P - 1
            g = fmt.gamma(c)
            for kind in ("wide", "moderate", "at prior"):
                rho = fmt.R(np.array(rng.choice([0.25, 0.1, 0.5]))).astype(fmt.dt)[()]
                if kind == "at prior":
                    a = np.log(float(rho) / (1 - float(rho))) + rng.normal(0, 0.05, (12, P - 1))
                else:
                    w = 40 if kind == "wide" else 5
                    a = rng.uniform(-w, w, (12, P - 1))
                a = fmt.R(a).astype(fmt.dt)
                K = _f1fp_kl_hazard(fmt, a, rho).astype(np.float64)
                for i in range(a.shape[0]):
                    kx, hce = _f1fp_kl_ref(a[i], rho)
                    assert abs(mp.mpf(float(K[i])) - kx) <= g * hce, (name, P, kind)    # |KL^ - KL| <= gamma_c (H + CE)
    # naive  sum q log(q/p)  with q from the direct survival product: NaN as soon as some 1 - sigmoid(a) rounds to 0
    for name, fmt in _F1FP_FMTS.items():
        a = fmt.R(np.array([[40.0, 0.0]])).astype(fmt.dt)
        rho = fmt.R(np.array(0.25)).astype(fmt.dt)[()]
        assert not np.isfinite(_f1fp_kl_naive(fmt, a, rho)[0])
        kx, hce = _f1fp_kl_ref(a[0], rho)
        assert abs(mp.mpf(float(_f1fp_kl_hazard(fmt, a, rho)[0])) - kx) <= fmt.gamma(4 * fmt.cf + 11) * hce


def _f1fp_kappa1(cf, u):
    g2, gcf, gcf1 = _f1fp_gam(2, u), _f1fp_gam(cf, u), _f1fp_gam(cf + 1, u)
    return (gcf + g2 / (np.e * (1 - g2))) * (1 + gcf1) + gcf1 * np.log(2.0)


def _f1fp_snell(fmt, ell, beta, a0):
    """W_l = softmin_beta(ell_l + beta L0, W_{l+1} + beta L1), L0 = -log lam0, L1 = -log(1-lam0), lam0 = sigmoid(a0).
    Returns computed W_1, exact W_1 (mpmath) and the rigorous accumulated bound sum_l tau_l of FP_F1.md."""
    mp.mp.dps = 40
    P, u, cf = len(ell), fmt.u, fmt.cf
    a0, beta = fmt.dt(a0), fmt.dt(beta)
    c0, c1 = fmt.mul(beta, _f1fp_softplus(fmt, -a0)), fmt.mul(beta, _f1fp_softplus(fmt, a0))
    bm, am = mp.mpf(float(beta)), mp.mpf(float(a0))
    L0x, L1x = mp.log1p(mp.exp(-am)), mp.log1p(mp.exp(am))
    W, Wx, bound = fmt.dt(ell[P - 1]), mp.mpf(float(ell[P - 1])), mp.mpf(0)
    k1 = _f1fp_kappa1(cf, u)
    for l in range(P - 1, 0, -1):
        x, y = fmt.add(fmt.dt(ell[l - 1]), c0), fmt.add(W, c1)
        yprime = mp.mpf(float(W)) + bm * L1x
        z = fmt.div(np.abs(fmt.sub(x, y)), beta)
        W = fmt.sub(np.minimum(x, y), fmt.mul(beta, fmt.log1p(fmt.exp(-z))))
        xx, yy = mp.mpf(float(ell[l - 1])) + bm * L0x, Wx + bm * L1x
        Wx = min(xx, yy) - bm * mp.log1p(mp.exp(-abs(xx - yy) / bm))
        xh, yh = mp.mpf(float(x)), mp.mpf(float(y))
        Wp = min(xh, yh) - bm * mp.log1p(mp.exp(-abs(xh - yh) / bm))
        g22 = (1 + u) * _f1fp_gam(2 * cf + 2, u) * bm
        bound += max(u * abs(xx) + g22 * L0x, u * abs(yprime) + g22 * L1x) + u * abs(Wp) + (1 + u) * bm * k1   # tau_l
    return W, Wx, bound


def _f1fp_snell_naive(fmt, ell, beta, a0):
    a0, beta = fmt.dt(a0), fmt.dt(beta)
    with np.errstate(all="ignore"):
        lam0 = fmt.div(fmt.dt(1), fmt.add(fmt.dt(1), fmt.exp(-a0)))
        W = fmt.dt(ell[-1])
        for l in range(len(ell) - 1, 0, -1):
            W = fmt.mul(-beta, fmt.log(fmt.add(fmt.mul(lam0, fmt.exp(fmt.div(-fmt.dt(ell[l - 1]), beta))),
                                               fmt.mul(fmt.sub(fmt.dt(1), lam0), fmt.exp(fmt.div(-W, beta))))))
    return float(W)


def test_f1fp_p9_soft_snell_recursion_bound_and_beta_to_zero():
    rng = np.random.default_rng(12)
    for name, fmt in _F1FP_FMTS.items():
        for P in (3, 8):
            for beta in (10.0, 1.0, 0.1, 1e-4, 1e-8):
                for trial in range(6):
                    ell = fmt.R(rng.uniform(0, 10, P)).astype(fmt.dt)
                    a0 = float(fmt.R(np.array(rng.uniform(-40, 40) if trial % 2 else rng.uniform(-3, 3))))
                    W, Wx, bound = _f1fp_snell(fmt, list(ell), float(fmt.R(np.array(beta))), a0)
                    err = abs(mp.mpf(float(W)) - Wx)
                    assert err <= bound, (name, P, beta, trial)
                    # a-priori corollary (Lambda = max ell = 10):
                    #   E_1 <= (P-1)(1+u)^{2(P-2)} [ (2+u) u Lambda + (1+u) beta (gamma_{2cf+3} max(L0,L1) + kappa_1) ]
                    u = fmt.u
                    bq = float(fmt.R(np.array(beta)))
                    Lm = max(float(mp.log1p(mp.exp(mp.mpf(a0)))), float(mp.log1p(mp.exp(-mp.mpf(a0)))))
                    apriori = (P - 1) * (1 + u) ** (2 * (P - 2)) * ((2 + u) * u * 10.0 + (1 + u) * bq * (
                        fmt.gamma(2 * fmt.cf + 3) * Lm + _f1fp_kappa1(fmt.cf, u)))
                    assert bound <= apriori * (1 + 1e-9)
                    if beta <= 1e-4:                                           # beta -> 0: no blow-up, E_1 -> 2(P-1) u Lambda
                        assert apriori <= 2.2 * (P - 1) * u * 10.0
    # naive evaluation  -beta log(lam0 e^{-ell/beta} + (1-lam0) e^{-W/beta})  fails:
    for name, fmt in _F1FP_FMTS.items():
        ell = [fmt.dt(5.0), fmt.dt(3.0), fmt.dt(4.0)]
        assert not np.isfinite(_f1fp_snell_naive(fmt, ell, 1e-3, 0.0))          # exp underflow -> log(0), every format
        W, Wx, bound = _f1fp_snell(fmt, ell, 1e-3, 0.0)
        assert abs(mp.mpf(float(W)) - Wx) <= bound and abs(float(W) - 3.0) < 0.01
        # 1 - sigmoid(40) rounds to 0: naive returns ell_1 = 10 although the exact value is ~4 (continuation is cheaper)
        Wn = _f1fp_snell_naive(fmt, [fmt.dt(10.0), fmt.dt(0.0)], 0.125, 40.0)
        W, Wx, bound = _f1fp_snell(fmt, [fmt.dt(10.0), fmt.dt(0.0)], 0.125, 40.0)
        assert abs(Wn - float(Wx)) > 4.0 and abs(mp.mpf(float(W)) - Wx) <= bound and abs(float(Wx) - 5.0) < 0.01


@settings(max_examples=100, deadline=None, derandomize=True)
@given(st.lists(st.floats(min_value=0.0, max_value=10.0, width=32), min_size=2, max_size=8),
       st.floats(min_value=2.0 ** -20, max_value=16.0, width=32), st.floats(min_value=-40.0, max_value=40.0, width=32),
       st.sampled_from(["f7", "b32", "b64"]))
def test_f1fp_p9_snell_bound_hypothesis(ell, beta, a0, name):
    fmt = _F1FP_FMTS[name]
    ell = [fmt.R(np.array(v)).astype(fmt.dt)[()] for v in ell]
    W, Wx, bound = _f1fp_snell(fmt, ell, float(fmt.R(np.array(beta))), float(fmt.R(np.array(a0))))
    assert abs(mp.mpf(float(W)) - Wx) <= bound


# ====================================================================================================
# PART [f1impl]  (merged from scratch/coord-3/wave3/impl-f1/test_impl_f1.py)
# ====================================================================================================
"""pytest for impl/f1_contractivity_extrapolation_halting.py against naive binary64 oracles (THM-F1). Runs in < 5 s.

Oracles: Gibbs closed form p0 e^{-ell/beta}/Z, brute-force simplex enumeration, complex step through naive (direct
product / direct exp) forms, exact Fraction and SymPy certificate identities (Thm B5), explicit tangent matrices,
longdouble projections. Failing naive forms are asserted to fail where the stable forms hold.
"""
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

for _p in Path(__file__).resolve().parents:
    if (_p / "impl" / "f1_contractivity_extrapolation_halting.py").is_file():
        sys.path[:0] = [str(_p / "impl"), str(_p / "verify")]
        break
import f1_contractivity_extrapolation_halting as F  # noqa: E402
from float_formats import rn_1_8_7 as rn_ref  # noqa: E402

U7, U32, U64 = 2.0 ** -8, 2.0 ** -24, 2.0 ** -53
PS = (3, 4, 6, 8)
LAMS = (0.3, 0.5, 0.8, 0.9, 1.0, 1.1, 1.5, 2.5)


def gam(a, u):
    return a * u / (1 - a * u)


def logit(p):
    return math.log(p / (1 - p))


# ------------------------------------------------------------------------------------------------ naive oracles
def p0_vec(P, lam0):
    lam0 = np.asarray(lam0, dtype=float)[..., None]
    j = np.arange(P)
    return np.where(j < P - 1, lam0 * (1 - lam0) ** j, (1 - lam0) ** (P - 1))


def naive_W1(ell, beta, lam0):
    """Gibbs free energy -beta log sum_l p0(l) e^{-ell_l/beta} (direct exp; complex-step safe)."""
    return -beta * np.log(np.sum(p0_vec(ell.shape[-1], lam0) * np.exp(-ell / np.asarray(beta)[..., None]), -1))


def naive_gibbs(ell, beta, lam0):
    g = p0_vec(ell.shape[-1], lam0) * np.exp(-ell / np.asarray(beta)[..., None])
    return g / g.sum(-1, keepdims=True)


def naive_q(a):
    """Direct product q_l = lam_l prod_{j<l} (1 - lam_j) with 1 - sigmoid(a) (the refuted form; complex-step safe)."""
    lam = 1 / (1 + np.exp(-a))
    S = np.cumprod(np.concatenate([np.ones_like(a[..., :1]), 1 - lam], -1), -1)
    return S * np.concatenate([lam, np.ones_like(a[..., :1])], -1)


def naive_L(a, ell, beta, lam0):
    q = naive_q(a)
    return np.sum(q * ell + np.asarray(beta)[..., None] * q * np.log(q / p0_vec(ell.shape[-1], lam0)), -1)


def naive_kl(a, lam0):
    q = naive_q(a)
    return np.sum(q * np.log(q / p0_vec(a.shape[-1] + 1, lam0)), -1)


# ------------------------------------------------------------------------------------------------ (1) halting
def test_rn_1_8_7_bit_identical_to_reference():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(4000) * 10.0 ** rng.uniform(-40, 38, 4000)).astype(np.float32)
    x = np.concatenate([x, np.float32([0.0, -0.0, 1 + 2 ** -8, 1 + 3 * 2 ** -8, 3.4e38, 1e-45, -2.5])])
    assert np.array_equal(F.rn_1_8_7(x).view(np.uint32), rn_ref(x).view(np.uint32))
    assert np.ndim(F.rn_1_8_7(np.float32(1.3))) == 0 and F.rn_1_8_7(x[::3]).shape == x[::3].shape


@pytest.mark.parametrize("P", PS)
def test_soft_snell_matches_gibbs_oracle_batched(P):
    rng = np.random.default_rng(P)
    B = 200
    ell = rng.uniform(-2, 3, (B, P))
    beta = np.exp(rng.uniform(np.log(0.3), np.log(16), B))           # per-sequence beta and prior hazard
    lam0 = rng.uniform(0.05, 0.95, B)
    a0 = np.log(lam0 / (1 - lam0))
    W, A, q = F.soft_snell(ell, beta, a0)
    assert W.shape == (B, P) and A.shape == (B, P - 1) and q.shape == (B, P)
    assert np.max(np.abs(W[:, 0] - naive_W1(ell, beta, lam0))) < 1e-11
    for l in range(P):                                               # W_l = free energy of the problem restarted at l
        assert np.max(np.abs(W[:, l] - naive_W1(ell[:, l:], beta, lam0))) < 1e-11
    assert np.max(np.abs(q - naive_gibbs(ell, beta, lam0))) < 1e-11
    assert np.max(np.abs(naive_q(A) - q)) < 1e-11                    # the hazards reproduce the Gibbs law
    assert np.max(np.abs(A - (a0[:, None] + (W[:, 1:] - ell[:, :-1]) / beta[:, None]))) < 1e-11
    assert np.max(np.abs(naive_L(A, ell, beta, lam0) - W[:, 0])) < 1e-11   # L(q*) = W_1
    for _ in range(5):                                               # global minimum over random gates
        assert np.all(naive_L(rng.normal(0, 2, (B, P - 1)), ell, beta, lam0) >= W[:, 0] - 1e-12)
    assert np.max(np.abs(q.sum(-1) - 1)) < 1e-14


def test_gibbs_law_brute_force_simplex_enumeration():
    n = 300
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    m = i + j <= n
    Q = np.stack([i[m], j[m], n - i[m] - j[m]], -1) / n
    ell = np.array([0.7, 0.2, 0.45])
    for beta, lam0 in ((1e-8, 0.3), (0.1, 0.3), (1.0, 0.6), (16.0, 0.2)):
        p0 = p0_vec(3, lam0)
        with np.errstate(divide="ignore", invalid="ignore"):
            Lg = Q @ ell + beta * np.sum(np.where(Q > 0, Q * np.log(Q / p0), 0.0), -1)
        W, _, q = F.soft_snell(ell, beta, logit(lam0))
        Lq = float(q @ ell + beta * np.sum(np.where(q > 0, q * np.log(np.where(q > 0, q, 1) / p0), 0.0)))
        assert abs(Lq - W[0]) < 1e-12 and Lq <= Lg.min() + 1e-12
        assert np.max(np.abs(Q[np.argmin(Lg)] - q)) <= 1.5 / n


def test_soft_snell_adjoint_is_q_star_complex_step_and_fd():
    rng = np.random.default_rng(1)
    for P in PS:
        ell, beta, lam0 = rng.normal(size=(64, P)), rng.uniform(0.2, 4, 64), rng.uniform(0.1, 0.9, 64)
        _, _, q = F.soft_snell(ell, beta, np.log(lam0 / (1 - lam0)))
        for l in range(P):
            cs = np.imag(naive_W1(ell + 1e-30j * np.eye(P)[l], beta, lam0)) / 1e-30
            assert np.max(np.abs(cs - q[:, l])) < 1e-11                      # dW_1/d ell_l = q*_l
            W = lambda t: F.soft_snell(ell + t * np.eye(P)[l], beta, np.log(lam0 / (1 - lam0)))[0][:, 0]  # noqa: E731
            h = 1e-3
            fd = (8 * (W(h) - W(-h)) - (W(2 * h) - W(-2 * h))) / (12 * h)
            assert np.max(np.abs(fd - q[:, l])) < 1e-9                       # the module's own W is consistent


@pytest.mark.parametrize("P", PS)
@pytest.mark.parametrize("beta", (1e-8, 0.05, 0.45, 2.0, 16.0))
def test_halting_loss_value_and_exact_gate_gradient(P, beta):
    rng = np.random.default_rng(P * 7 + int(beta * 100))
    B, lam0 = 32, 0.35
    a0 = logit(lam0)
    a, ell = rng.normal(0, 2, (B, P - 1)), rng.normal(size=(B, P)) + 5.0
    L, q, ga = F.halting_loss(a, ell, beta, a0)
    assert np.max(np.abs(L - naive_L(a, ell, beta, lam0))) < 1e-11
    assert np.max(np.abs(q - naive_q(a))) < 1e-13
    for l in range(P - 1):                                           # dL/da_l against complex step of the naive L
        cs = np.imag(naive_L(a + 1e-30j * np.eye(P - 1)[l], ell, beta, lam0)) / 1e-30
        assert np.max(np.abs(cs - ga[:, l])) < 1e-11
    for l in range(P):                                               # dL/d ell_l = q_l for ANY gate
        cs = np.imag(naive_L(a, ell + 1e-30j * np.eye(P)[l], beta, lam0)) / 1e-30
        assert np.max(np.abs(cs - q[:, l])) < 1e-11
    W, A, qs = F.soft_snell(ell, beta, a0)                           # stationarity exactly at the soft-Snell hazards
    Ls, qq, gs = F.halting_loss(A, ell, beta, a0)
    if beta >= 0.05:
        assert np.max(np.abs(Ls - W[:, 0])) < 1e-11 and np.max(np.abs(gs)) < 1e-11 and np.max(np.abs(qq - qs)) < 1e-12
    assert np.max(np.abs(F.kl_hazard(a, a0) - naive_kl(a, lam0))) < 1e-11
    lamb = np.full(B, 2.0)                                           # batch-shaped beta and a0 broadcast
    assert np.allclose(F.halting_loss(a, ell, lamb, np.full(B, a0))[0], F.halting_loss(a, ell, 2.0, a0)[0], 0, 1e-14)


def test_survival_forms_and_hazards_to_q():
    rng = np.random.default_rng(2)
    a = rng.uniform(-5, 5, (50, 7))
    S_naive = np.concatenate([np.ones((50, 1)), np.cumprod(1 - 1 / (1 + np.exp(-a)), -1)], -1)
    assert np.max(np.abs(F.survival(a) / S_naive - 1)) < 1e-13
    assert np.max(np.abs(np.exp(F.survival(a, log=True)) / S_naive - 1)) < 1e-13
    assert np.max(np.abs(F.hazards_to_q(a) - naive_q(a))) < 1e-13
    assert F.hazards_to_q(np.zeros((4, 0))).tolist() == [[1.0]] * 4                    # P = 1


def test_naive_forms_fail_where_stable_forms_hold():
    # survival: 1 - fl(sigmoid(a)) = 0 for a >= 37.5 (b64), 17.4 (b32)
    for dt, big in ((np.float64, 40.0), (np.float32, 18.0)):
        a = np.array([[big, 0.0]], dt)
        assert (1 - F.sigmoid(a[0, 0])) == 0
        exact = math.exp(-big) / (1 + math.exp(-big))
        assert abs(F.survival(a)[0, 1] / exact - 1) < 4 * np.finfo(dt).eps
        assert abs(F.survival(a, log=True)[0, 1] + math.log1p(math.exp(big))) <= 2 * np.finfo(dt).eps * big
    a = np.array([[40.0, 0.0]])
    with np.errstate(divide="ignore", invalid="ignore"):
        assert not np.isfinite(naive_kl(a, 0.25)[0])                 # 0 * log 0 -> NaN
    s40 = math.exp(-40) / (1 + math.exp(-40))
    kl_exact = (1 - s40) * math.log((1 - s40) / 0.25) + s40 * (0.5 * math.log(0.5 / 0.1875) + 0.5 * math.log(0.5 / 0.5625))
    assert abs(F.kl_hazard(a, logit(0.25))[0] - kl_exact) < 1e-15 * 2
    # soft Snell: direct exp underflows (log 0) at beta = 1e-3; 1 - sigmoid(40) = 0 gives W = 10 instead of 5
    with np.errstate(divide="ignore"):
        Wn = -1e-3 * np.log(0.5 * np.exp(-np.array([5.0, 3.0, 4.0]) / 1e-3) @ np.array([1, 0.5, 0.5]))
    assert not np.isfinite(Wn)
    W, _, q = F.soft_snell([5.0, 3.0, 4.0], 1e-3, 0.0)
    assert abs(W[0] - (3 + 1e-3 * math.log(4))) < 1e-12 and q[1] > 1 - 1e-12
    lam0 = float(F.sigmoid(40.0))
    Wnaive = -0.125 * math.log(lam0 * math.exp(-80) + (1 - lam0) * 1.0) if lam0 < 1 else 10.0
    assert Wnaive == 10.0 and abs(F.soft_snell([10.0, 0.0], 0.125, 40.0)[0][0] - 5.0) < 1e-3
    # recentring: ell + 1e6 makes the direct Gibbs form 0/0, the module returns the identical law
    ell = np.array([0.4, 0.1, 0.25, 0.3]) + 1e6
    with np.errstate(invalid="ignore"):
        assert not np.all(np.isfinite(naive_gibbs(ell[None], np.array([0.5]), 0.3)))
    W1, _, q1 = F.soft_snell(ell, 0.5, logit(0.3))
    W2, _, q2 = F.soft_snell(ell - 1e6, 0.5, logit(0.3))            # exact (Sterbenz) subtraction
    assert np.array_equal(q1, q2) and abs(W1[0] - 1e6 - W2[0]) < 1e-9


def test_beta_range_and_hard_snell_limit():
    rng = np.random.default_rng(3)
    for P in PS:
        for beta in (1e-8, 1e-6, 1e-4, 1e-2, 1.0, 16.0):
            ell, a0 = rng.uniform(0, 10, (100, P)), rng.uniform(-40, 40, 100)
            for dt in (np.float64, np.float32):
                W, A, q = F.soft_snell(ell, beta, a0, dt)
                assert np.all(np.isfinite(W)) and np.all(np.isfinite(q)) and W.dtype == dt
                assert np.max(np.abs(q.sum(-1) - 1)) < 4 * P * np.finfo(dt).eps
            W, A, q = F.soft_snell(ell, beta, a0)
            logp0 = -np.where(np.arange(P) < P - 1, F.softplus(-a0)[:, None], 0) - np.arange(P) * F.softplus(a0)[:, None]
            upper = np.min(ell - beta * logp0, -1)                    # W_1 <= ell_l - beta log p0(l) for every l
            assert np.all(W[:, 0] >= ell.min(-1) - 1e-12) and np.all(W[:, 0] <= upper + 1e-12)
            if beta <= 1e-6:                                         # hard Snell envelope min_{j >= l} ell_j
                snell = np.minimum.accumulate(ell[:, ::-1], -1)[:, ::-1]
                assert np.all(np.abs(W - snell) <= beta * (np.abs(logp0).max() + 1) * P + 1e-12)


@pytest.mark.parametrize("P", (3, 8))
def test_soft_snell_187_states_binary32_recursion_parity(P):
    """(1,8,7)-stored losses, binary32 recursion. Stated bounds: Part C Thm 9.2(ii) a-priori bound E on the binary32
    recursion (+ 2u(Delta + max|ell|) for the recentring and the final shift), plus the input rounding <= u7 max|ell|
    (softmin is 1-Lipschitz in the sup norm)."""
    rng = np.random.default_rng(P)
    cf, u = 4, U32
    k1 = (gam(cf, u) + gam(2, u) / (math.e * (1 - gam(2, u)))) * (1 + gam(cf + 1, u)) + gam(cf + 1, u) * math.log(2)
    for beta in (1e-8, 1e-4, 1e-2, 0.1, 1.0, 10.0, 16.0):
        ell = rng.uniform(0, 10, (256, P))
        ell7 = F.rn_1_8_7(ell).astype(np.float64)
        b32, a0 = float(np.float32(beta)), rng.uniform(-40, 40, 256).astype(np.float32).astype(np.float64)
        W32 = F.soft_snell(ell7.astype(np.float32), b32, a0.astype(np.float32), np.float32)[0][:, 0].astype(np.float64)
        W64 = F.soft_snell(ell7, b32, a0)[0][:, 0]
        Wtrue = F.soft_snell(ell, b32, a0)[0][:, 0]
        Lm = np.maximum(F.softplus(a0), F.softplus(-a0))
        Delta = np.ptp(ell7, -1)
        E = (P - 1) * (1 + u) ** (2 * (P - 2)) * ((2 + u) * u * Delta + (1 + u) * b32 * (gam(2 * cf + 3, u) * Lm + k1))
        E += 2 * u * (Delta + ell7.max(-1))
        assert np.all(np.abs(W32 - W64) <= E)
        assert np.all(np.abs(W32 - Wtrue) <= E + U7 * ell.max(-1) + 1e-12)
        rel_l2 = np.linalg.norm(W32 - Wtrue) / np.linalg.norm(Wtrue)
        assert rel_l2 <= U7 * 10 / np.min(np.abs(Wtrue)) + np.max(E / np.abs(Wtrue))


@pytest.mark.parametrize("P", PS)
def test_binary32_halting_dtype_and_kl_hazard_bound(P):
    """Part C Thm 9.1: |KL^ - KL| <= gamma_c (H(q) + CE(q, p0)), c = (P+1) c_f + 4P - 1 (binary32 c_f = 4), for
    (1,8,7)-stored and wide logits alike; the naive sum q log(q/p0) is NaN as soon as 1 - sigmoid(a) rounds to 0."""
    rng = np.random.default_rng(10 + P)
    c = (P + 1) * 4 + 4 * P - 1
    for width in (40.0, 5.0, 0.05):
        lam0 = float(np.float32(rng.choice([0.1, 0.25, 0.5])))
        a = F.rn_1_8_7(logit(lam0) + rng.uniform(-width, width, (64, P - 1)))
        a0 = np.float32(logit(lam0))
        K32 = F.kl_hazard(a, a0)
        K64 = F.kl_hazard(a.astype(np.float64), float(a0))
        q = F.hazards_to_q(a.astype(np.float64))
        p0 = p0_vec(P, float(F.sigmoid(np.float64(a0))))
        hce = -np.sum(np.where(q > 0, q * (np.log(np.where(q > 0, q, 1)) + np.log(p0)), 0), -1)
        assert K32.dtype == np.float32 and np.all(np.abs(K32 - K64) <= gam(c, U32) * hce + 1e-30)
        ell = rng.uniform(0, 10, (64, P)).astype(np.float32)
        L32, q32, g32 = F.halting_loss(a, ell, np.float32(0.3), a0)
        L64, q64, g64 = F.halting_loss(a.astype(np.float64), ell.astype(np.float64), 0.3, float(a0))
        assert L32.dtype == q32.dtype == g32.dtype == np.float32
        assert np.max(np.abs(L32 - L64)) < 64 * P * U32 * 10 and np.max(np.abs(q32 - q64)) < 16 * P * U32
    a = np.float32([[18.0] + [0.0] * (P - 2)])
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = 1 / (1 + np.exp(-a))
        qn = np.cumprod(np.concatenate([np.float32([[1]]), 1 - lam], -1), -1) * np.concatenate([lam, [[1]]], -1)
        assert not np.isfinite(np.sum(qn * np.log(qn / p0_vec(P, 0.25).astype(np.float32))))
    assert np.isfinite(F.kl_hazard(a, np.float32(logit(0.25)))[0])


def test_cost_model_guard_reproduces_table_and_never_regresses():
    def block_costs(N, r):
        return dict(fwd=4 * N * r + 3 * N - r + 1, adj_full=8 * N * r + 5 * N + 2 * r, power=4 * N * r + 7 * N + 2,
                    gate=2 * N + 1, fwd_bytes=8 * (N + r), tape=8 * (N + r + 1))
    _, _, q = F.soft_snell(2 * 0.6 ** np.arange(1, 9), 0.2, logit(0.3))
    assert abs(float(np.arange(1, 9) @ q) - 5.9952) < 5e-5                      # E[depth] of Table T9.1
    table = {1024: (1051393, 2102784, 1055746, 2049, 10240, 10248, 8411144, 6314930),
             32768: (1073831937, 2147663872, 1073971202, 65537, 327680, 327688, 8590655496, 6438214648)}
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        c = block_costs(N, N // 4)
        cost, use = F.halting_cost(q, c["fwd"], c["gate"])
        assert use and cost < 8 * c["fwd"] and 0.245 < 1 - cost / (8 * c["fwd"]) < 0.252
        if N in table:
            assert (c["fwd"], c["adj_full"], c["power"], c["gate"], c["fwd_bytes"], c["tape"], 8 * c["fwd"],
                    round(float(cost))) == table[N]
        c1 = block_costs(N, 1)                                       # r = 1, gate never stops early: guard disables it
        cost, use = F.halting_cost(np.eye(8)[-1], c1["fwd"], c1["gate"])
        assert not use and min(cost, 8 * c1["fwd"]) == 8 * c1["fwd"]
    qb = np.stack([q, np.eye(8)[-1]])                                # batched
    assert F.halting_cost(qb, 1000, 10)[1].tolist() == [True, False]


# ---------------------------------------------------------------------------------- (2) supervision weights
def _L_aff(Lam, P, k):
    s = P - 1
    return 1 + 2 * k / s if Lam == 1 else 1 + 2 * Lam ** s * (1 - Lam ** k) / (1 - Lam ** s)


def test_two_depth_weights_vs_textbook_and_exact_suboptimality():
    for Lam in LAMS:
        for k in range(1, 9):
            (wm1, wP), V = F.two_depth_weights(Lam, k)
            if Lam != 1.0:
                a = (1 - Lam ** (k + 1)) / (1 - Lam)
                assert abs(wP - a / (2 * a - 1)) < 1e-11 and abs(math.sqrt(V) - (2 * a - 1)) < 1e-11 * V
            b = math.sqrt(V) / 2 - 0.5
            for x in np.linspace(0.05, 0.95, 19):                     # E(w)^2 = a^2/w_P + b^2/w_{P-1}, minimised at w*
                E2 = (1 + b) ** 2 / x + b ** 2 / (1 - x)
                assert E2 >= V * (1 - 1e-14) and abs(E2 / V - 1 - (x - wP) ** 2 / (x * (1 - x))) < 1e-12
    assert F.two_depth_weights(0.8, 3)[1] == pytest.approx(4.904 ** 2, rel=1e-12)       # Part B table


def _odd_cert(Lam, q, om, y0, x1, y1, y, z, n2):
    """Both sides of the Thm B5 certificate identity (k = 2q - 1 >= 3) with multipliers om from the module."""
    sg = sum(Lam ** (2 * i) for i in range(q))
    pi_, T = Lam ** (2 * q), Lam * sg
    al, be = (pi_ + Lam ** 2 * (2 * sg - 1)) / (4 * Lam ** 2 * sg), sg * (1 + Lam ** 2) / (4 * (sg - 1))
    ga, et = (1 + Lam ** 2) / (4 * pi_), (1 + Lam ** 2) / (4 * Lam ** 2)
    lhs = om[0] * n2(y0) + om[1] * n2(x1) + om[2] * n2(y1) - n2(z)
    ry, rz = y - (2 * sg - 1) * y1, z - pi_ * x1 - sg * (1 + Lam ** 2) * y1
    sos = (Lam ** 2 * sg * (2 * sg - 1) / 2 * n2(y0 + y1) + 1 / (2 * Lam ** 2 * sg) * n2(rz)
           + Lam ** 2 * sg * (1 + Lam ** 2) / (4 * (sg - 1) * pi_) * n2(ry - (sg - 1) / (Lam ** 2 * sg) * rz))
    slack = (al * (T ** 2 * n2(y1 - y0) - n2(z - x1)) + be * ((sg - 1) ** 2 * n2(y1 - y0) - n2(y - y1))
             + ga * (pi_ ** 2 / Lam ** 2 * n2(y1 - x1) - n2(z - y)) + et * (Lam ** 2 * n2(y - x1) - n2(z - y1)))
    return lhs, sos + slack


class _V(tuple):
    def __add__(s, o):
        return _V(a + b for a, b in zip(s, o))

    def __sub__(s, o):
        return _V(a - b for a, b in zip(s, o))

    def __rmul__(s, c):
        return _V(c * a for a in s)


def test_three_depth_weights_exact_certificate_identity_fraction():
    n2 = lambda v: sum(a * a for a in v)  # noqa: E731
    vecs = [_V(Fraction(int(t)) for t in row) for row in np.random.default_rng(4).integers(-5, 6, size=(5, 4))]
    for Lam in (Fraction(1, 2), Fraction(4, 5), Fraction(1), Fraction(3, 2), Fraction(7, 3)):
        w, V = F.three_depth_weights(Lam, 1)                         # k = 1 identity, lambda_13 = 1/2, lambda_23 = mu
        om = [V * x for x in w]
        assert om == [Lam ** 2, Lam ** 2, 1 + 2 * Lam ** 2] and V == 1 + 4 * Lam ** 2
        u1, u2, u3, u4 = vecs[:4]
        mu = (1 + Lam ** 2) / (2 * Lam ** 2)
        rhs = (Lam ** 2 / 2 * n2(u1 + u3) + n2(u4 - Lam ** 2 * u2 - (1 + Lam ** 2) * u3) / (2 * Lam ** 2)
               + (Lam ** 2 * n2(u1 - u3) - n2(u2 - u4)) / 2 + mu * (Lam ** 2 * n2(u2 - u3) - n2(u3 - u4)))
        assert sum(o * n2(v) for o, v in zip(om, vecs[:3])) - n2(u4) == rhs
        for q in (2, 3, 5):
            w, V = F.three_depth_weights(Lam, 2 * q - 1)
            lhs, rhs = _odd_cert(Lam, q, [V * x for x in w], *vecs, n2)
            assert lhs == rhs and sum(w) == 1 and V == 1 + 4 * (Lam * sum(Lam ** (2 * i) for i in range(q))) ** 2
            we, Ve = F.three_depth_weights(Lam, 2 * q)               # even k: Thm B1 applied to Phi^2
            (b2, a2), V2 = F.two_depth_weights(Lam ** 2, q)
            assert we == (b2, 0, a2) and Ve == V2


def test_three_depth_weights_symbolic_and_cancellation_free():
    sp = pytest.importorskip("sympy")
    L = sp.symbols("Lambda", positive=True)
    for k in (1, 3, 5, 7, 2, 4, 6):
        w, V = F.three_depth_weights(L, k)
        om = [sp.expand(sp.cancel(V * x)) for x in w]
        assert sp.simplify(sum(om) - V) == 0
        for o in om:                                                 # every multiplier: polynomial, coefficients >= 0
            assert o == 0 or all(c >= 0 for c in sp.Poly(o, L).coeffs())
        if k % 2:
            T = sum(L ** j for j in range(1, k + 1, 2))
            text = [T * (2 * T - L), L ** (k + 1), 1 - L ** (k + 1) + T * (2 * T + L)]   # Thm B5 textbook form
            assert all(sp.simplify(o - t) == 0 for o, t in zip(om, text)) and sp.simplify(V - 1 - 4 * T ** 2) == 0
    # floating point: the textbook geometric form is 0/0 at Lam = 1 and loses digits near it; the module does not
    with pytest.raises(ZeroDivisionError):
        (1 - 1.0 ** 6) / (1 - 1.0)
    for Lam in (1.0, 1 - 1e-9, 1 + 3e-8):
        for k in range(1, 9):
            wf, Vf = F.three_depth_weights(Lam, k)
            wx, Vx = F.three_depth_weights(Fraction(Lam), k)
            assert abs(Vf / float(Vx) - 1) < 1e-14 and max(abs(a - float(b)) for a, b in zip(wf, wx)) < 1e-15
    Lam, k = 1 - 1e-9, 5
    a_text = (1 - Lam ** (k + 1)) / (1 - Lam)
    a_exact = float(sum(Fraction(Lam) ** j for j in range(k + 1)))
    assert abs(a_text / a_exact - 1) > 1e-10                          # textbook loses ~7 digits


def test_three_depth_extremal_orbit_and_random_lipschitz_maps():
    rng = np.random.default_rng(5)
    for Lam in LAMS:
        c, s = (1 - Lam ** 2) / (1 + Lam ** 2), 2 * Lam / (1 + Lam ** 2)
        f1, f2 = np.array([1.0, Lam]) / math.hypot(1, Lam), np.array([Lam, -1.0]) / math.hypot(1, Lam)
        M = np.outer(f1, f2) + np.outer(f2, f1)
        t = np.array([c, s]) - Lam * M @ np.array([-1.0, 0.0])
        u = [np.array([-1.0, 0.0])]
        for _ in range(10):
            u.append(Lam * M @ u[-1] + t)
        for k in range(1, 9):                                        # u[0..2] = depths P-2, P-1, P with d = 1
            assert abs(u[2 + k] @ u[2 + k] / F.three_depth_weights(Lam, k)[1] - 1) < 1e-11
        for _ in range(20):                                          # upper bound on random Lipschitz maps
            A = rng.normal(size=(4, 4))
            A *= Lam / np.linalg.norm(A, 2)
            bvec, z = rng.normal(size=4), [rng.normal(size=4)]
            for _ in range(10):
                z.append(np.tanh(A @ z[-1]) + bvec)
            for k in range(1, 8):
                w, V = F.three_depth_weights(Lam, k)
                assert z[2 + k] @ z[2 + k] <= V * sum(wi * (zi @ zi) for wi, zi in zip(w, z[:3])) * (1 + 1e-12)


def test_commensurate_dispatcher_and_robust_table():
    for Lam in LAMS:
        for P in (2,) + PS:
            for m in (1, 2, 3):
                w, V = F.commensurate_weights(Lam, P, m * (P - 1))
                assert abs(math.sqrt(V) / _L_aff(Lam, P, m * (P - 1)) - 1) < 1e-11       # attained by the affine map
                (b, a), V1 = F.two_depth_weights(Lam ** (P - 1), m)
                assert len(w) == P and w[0] == b and w[-1] == a and V == V1 and not any(w[1:-1])
            for k in range(1, 9):
                w, V = F.supervision_weights(Lam, P, k)
                assert len(w) == P and abs(sum(w) - 1) < 1e-14 and min(w) >= 0
                assert _L_aff(Lam, P, k) ** 2 <= V * (1 + 1e-12)       # proven bracket L_aff <= sqrt(V*) <= sqrt(V)
                if P == 3 and k % 2:
                    assert w == F.three_depth_weights(Lam, k)[0]
    for (P, Lam, K), (w, R) in F.ROBUST_W.items():
        assert len(w) == P and abs(sum(w) - 1) < 2e-4 and 1 < R < 1.15
        if P == 3:                                                   # certificate upper bound on each regret
            ub = max(math.sqrt(max(ws / wl for ws, wl in zip(F.three_depth_weights(Lam, k)[0], w)))
                     for k in range(1, K + 1))
            assert R <= ub + 1e-3


def test_robust_weights_regret_by_sdp():
    cp = pytest.importorskip("cvxpy")
    Lam, P, K = 1.0, 3, 4
    w, R = F.ROBUST_W[(P, Lam, K)]
    regrets = []
    for k in range(1, K + 1):
        n = P + k
        G = cp.Variable((n, n), PSD=True)
        e = np.eye(n)
        A = lambda i, j: np.outer(e[i] - e[j], e[i] - e[j])  # noqa: E731
        cons = [cp.trace((A(i + 1, j + 1) - Lam ** 2 * A(i, j)) @ G) <= 0 for i in range(n - 1) for j in range(i + 1, n - 1)]
        cons.append(sum(w[l] * G[l, l] for l in range(P)) <= 1)
        pr = cp.Problem(cp.Maximize(G[n - 1, n - 1]), cons)
        pr.solve(solver="CLARABEL")
        regrets.append(math.sqrt(pr.value / F.three_depth_weights(Lam, k)[1]))
    assert abs(max(regrets) - R) < 1e-3


def test_weight_rounding_to_1_8_7_is_harmless():
    for Lam in LAMS:
        for k in range(1, 9):
            for w, V in (F.two_depth_weights(Lam, k), F.three_depth_weights(Lam, k)):
                w = np.array(w)
                wh = F.rn_1_8_7(w).astype(np.float64)
                wh /= wh.sum()
                assert np.linalg.norm(wh - w) / np.linalg.norm(w) <= 2 * U7
                nz = w > 0
                assert np.max(w[nz] / wh[nz]) <= 1 + 2.1 * U7       # E_k(w^)^2 / V <= max_l w_l / w^_l
                if len(w) == 2:                                      # exact two-depth formula: second order in u
                    t = w[1]
                    assert math.sqrt(1 + (wh[1] - t) ** 2 / (wh[1] * (1 - wh[1]))) <= 1 + 3.1e-5


# --------------------------------------------------------------------------------------------- (3) stability
def _pi_ref(x):
    x = np.asarray(x, np.longdouble)
    return (x / np.sqrt(np.sum(np.sort(x * x, -1), -1, keepdims=True) / x.shape[-1])).astype(np.float64)


@pytest.mark.parametrize("d", (777, 1023, 1024, 4096))
def test_rms_normalize_componentwise_bounds_and_187_parity(d):
    rng = np.random.default_rng(d)
    X = np.stack([rng.normal(size=d), 1e15 * rng.normal(size=d), np.ones(d),
                  np.where(np.arange(d) == 3, 1e4, rng.uniform(0.5, 1, d)), 1e-15 * rng.standard_cauchy(d)])
    n = math.ceil(math.log2(d))
    for fmt, dt, u in (("f64", np.float64, U64), ("f32", np.float32, U32)):
        xin = X.astype(dt).astype(np.float64)
        y = F.rms_normalize(X, fmt)
        ref = _pi_ref(xin)
        assert y.dtype == dt and np.all(np.abs(y - ref) <= gam(n / 2 + 3, u) * np.abs(ref) + 1e-300)
    x7 = F.rn_1_8_7(X).astype(np.float64)
    y7 = F.rms_normalize(X, "f187").astype(np.float64)
    ref7 = _pi_ref(x7)
    assert np.all(np.abs(y7 - ref7) <= (U7 + gam(n / 2 + 2.5, U32) * (1 + U7)) * np.abs(ref7))
    ref = _pi_ref(X)                                                 # vs binary64 Pi of the unrounded input
    assert np.all(np.linalg.norm(y7 - ref, axis=-1) <= 2.05 * U7 * math.sqrt(d))
    assert F.rms_normalize(X.reshape(5, 1, d), "f187").shape == (5, 1, d)


def test_rms_normalize_naive_forms_fail():
    x = np.random.default_rng(6).normal(size=1024).astype(np.float32)
    with np.errstate(all="ignore"):
        for s in (1e20, 1e-25):                                      # unscaled binary32 sum of squares
            xs = (x * np.float32(s)).astype(np.float32)
            naive = xs / np.sqrt(np.sum(xs * xs, dtype=np.float32) / np.float32(1024))
            assert not np.all(np.isfinite(naive)) or np.all(naive == 0)
            y = F.rms_normalize(xs, "f32")
            assert np.all(np.abs(y - _pi_ref(xs)) <= gam(8, U32) * np.abs(_pi_ref(xs)))
    for d in (1024, 32768):                                          # pure (1,8,7) recursive accumulation saturates
        acc = np.float32(0)
        for _ in range(d):
            acc = F.rn_1_8_7(acc + np.float32(1))
        assert float(acc) == 256.0 and float(F.rn_1_8_7(1 / np.sqrt(acc / np.float32(d)))) > 1.9
        assert np.all(F.rms_normalize(np.ones(d), "f187") == 1.0)
    with np.errstate(invalid="ignore"):
        assert np.all(np.isnan(F.rms_normalize(np.zeros(8))))


def _block(W1, W2):
    def f(u):
        return np.tanh(u @ W1.T) @ W2.T

    def f_vjp(u, z):
        h = np.tanh(W1 @ u)
        v = (1 - h * h) * (W2.T @ z)
        return W1.T @ v, (np.outer(v, u), np.outer(z, h))
    return f, f_vjp


def _naive_loss(z0, W1, W2, w, b, tgt, P, post, beta=0.3, lam0=0.3):
    """Complex-safe oracle: naive forward, ell_l = |u_l - t|^2/(2d), gates a_l = <w, u_l> + b, naive halting loss."""
    d = z0.shape[0]
    pi = lambda y: math.sqrt(d) * y / np.sqrt(np.sum(y * y))  # noqa: E731
    z, us = z0, []
    for _ in range(P):
        z = pi(z + W2 @ np.tanh(W1 @ z)) if post else z + W2 @ np.tanh(W1 @ pi(z))
        us.append(z if post else pi(z))
    ell = np.array([np.sum((u - tgt) ** 2) / (2 * d) for u in us])
    a = np.array([w @ u + b for u in us[:-1]])
    return naive_L(a, ell, beta, lam0)


def _module_grads(z0, W1, W2, w, b, tgt, P, post, beta=0.3, lam0=0.3):
    d = z0.shape[0]
    f, f_vjp = _block(W1, W2)
    if post:
        us, ys = F.postnorm_forward(z0, f, P)
    else:
        xs = F.prenorm_forward(z0, f, P)
        us = [F.rms_normalize(x, "f64") for x in xs]
    ell = np.array([np.sum((u - tgt) ** 2) / (2 * d) for u in us[1:]])
    a = np.array([w @ u + b for u in us[1:-1]])
    L, q, ga = F.halting_loss(a, ell, beta, logit(lam0))
    gs = [None] + [q[l] * (us[l + 1] - tgt) / d + (ga[l] * w if l < P - 1 else 0) for l in range(P)]
    z0b, (W1b, W2b) = F.postnorm_vjp(us, ys, gs, f_vjp) if post else F.prenorm_vjp(xs, gs, f_vjp)
    return L, dict(z0=z0b, W1=W1b, W2=W2b, w=sum(ga[l] * us[l + 1] for l in range(P - 1)), b=np.sum(ga))


@pytest.mark.parametrize("d", (7, 777, 1023))
@pytest.mark.parametrize("P", PS)
def test_post_and_prenorm_vjp_vs_complex_step(d, P):
    rng = np.random.default_rng(d + P)
    r = min(8, d - 2)
    for post in (True, False):
        for kappa in ((1.0, 1e4, 1e8) if d == 777 and P == 4 else (1e2,)):
            U, _ = np.linalg.qr(rng.normal(size=(d, r)))
            V, _ = np.linalg.qr(rng.normal(size=(r, r)))
            W1 = (V * np.geomspace(1, 1 / kappa, r)) @ U.T * 2.0
            W2 = 0.6 * rng.normal(size=(d, r)) / math.sqrt(r)
            z0 = rng.normal(size=d) * (1.0 if post else 1.7)
            if post:
                z0 = math.sqrt(d) * z0 / np.linalg.norm(z0)
            args = dict(z0=z0, W1=W1, W2=W2, w=rng.normal(size=d) / math.sqrt(d), b=np.array(0.3))
            tgt = rng.normal(size=d)
            L, G = _module_grads(*args.values(), tgt, P, post)
            assert abs(L - _naive_loss(*args.values(), tgt, P, post)) < 1e-12
            for key in args:
                for _ in range(2):                                   # directional derivatives along unit directions
                    v = rng.normal(size=np.shape(args[key]))
                    v = v / np.linalg.norm(v)
                    pert = {k: (x + 1e-30j * v if k == key else x) for k, x in args.items()}
                    cs = np.imag(_naive_loss(*pert.values(), tgt, P, post)) / 1e-30
                    assert abs(cs - np.sum(G[key] * v)) < 1e-11 * max(1.0, np.linalg.norm(G[key])), (key, post)


@pytest.mark.parametrize("P", PS)
def test_vjp_on_187_state_tapes_relative_l2_parity(P):
    """States stored in (1,8,7) by the engine Pi, reverse sweep in binary64 on those tapes: gradient rel-L2 error is O(u7)
    (Part A §8 A7.2: measured, not proven). Measured max 10.7 u7 (d = 1023, P = 6); asserted envelope 4 P u7."""
    for d in (777, 1023):
        rng = np.random.default_rng(d + P)
        W1, W2 = rng.normal(size=(8, d)) / math.sqrt(d) * 2, 0.6 * rng.normal(size=(d, 8)) / math.sqrt(8)
        f, f_vjp = _block(W1, W2)
        u0, g = rng.normal(size=d), rng.normal(size=d)
        u0 *= math.sqrt(d) / np.linalg.norm(u0)
        out = []
        for fmt in ("f64", "f187"):
            us, ys = F.postnorm_forward(u0, f, P, fmt)
            assert us[-1].dtype == (np.float64 if fmt == "f64" else np.float32)
            out.append(F.postnorm_vjp([np.asarray(u, np.float64) for u in us], ys, [None] * P + [g], f_vjp))
        assert np.linalg.norm(out[1][0] - out[0][0]) <= 4 * P * U7 * np.linalg.norm(out[0][0])
        for a, b in zip(out[1][1], out[0][1]):
            assert np.linalg.norm(a - b) <= 4 * P * U7 * np.linalg.norm(b)


def test_prenorm_needs_its_own_recursion():
    """The post-norm recursion (I + J)^T DPi applied to pre-norm tapes is wrong (lead's 'same for pre-norm' corrected)."""
    rng = np.random.default_rng(9)
    d, r, P = 9, 5, 4
    W1, W2 = rng.normal(size=(r, d)) / 3, rng.normal(size=(d, r)) / 2
    f, f_vjp = _block(W1, W2)
    x0, g = rng.normal(size=d) * 1.5, rng.normal(size=d)
    xs = F.prenorm_forward(x0, f, P)
    good = F.prenorm_vjp(xs, [None] * P + [g], f_vjp)[0]
    wrong = F.postnorm_vjp([F.rms_normalize(x, "f64") for x in xs], xs[1:], [None] * P + [g], f_vjp)[0]
    loss = lambda x: np.sum(g * (lambda y: math.sqrt(d) * y / np.sqrt(np.sum(y * y)))(  # noqa: E731
        (lambda z: [z := z + W2 @ np.tanh(W1 @ (math.sqrt(d) * z / np.sqrt(np.sum(z * z)))) for _ in range(P)][-1])(x)))
    cs = np.array([np.imag(loss(x0 + 1e-30j * e)) / 1e-30 for e in np.eye(d)])
    assert np.max(np.abs(cs - good)) < 1e-13 and np.max(np.abs(cs - wrong)) > 1e-2


def _planted(d, r, c, scale, seed):
    rng = np.random.default_rng(seed)
    us = rng.normal(size=d)
    us *= math.sqrt(d) / np.linalg.norm(us)
    W1, W2 = rng.normal(size=(r, d)) / math.sqrt(d), scale * rng.normal(size=(d, r)) / math.sqrt(r)
    h = np.tanh(W1 @ us)
    return us, W1, W2 + np.outer(c * us - W2 @ h, h) / (h @ h)


def test_power_rho_estimate_and_rigorous_gain_lower_bound():
    for c, scale in ((0.8, 0.9), (0.1, 1.6)):                        # planted tanh block, explicit tangent matrix
        d, r = 12, 8
        us, W1, W2 = _planted(d, r, c, scale, 0)
        h = np.tanh(W1 @ us)
        J = W2 @ ((1 - h * h)[:, None] * W1)
        Q, _ = np.linalg.qr(np.column_stack([us, np.eye(d)[:, :d - 1]]))
        B = Q[:, 1:]
        M = B.T @ (np.eye(d) + J) @ B / (1 + c)
        rho = np.max(np.abs(np.linalg.eigvals(M)))
        Mv = lambda v: ((v + J @ v) - us * (us @ (v + J @ v)) / d) / (1 + c)  # noqa: E731
        v0 = np.random.default_rng(7).normal(size=d)
        v0 -= us * (us @ v0) / d
        for k, tol in ((20, 2e-3), (40, 1e-5)):
            est, lg = F.power_rho(Mv, v0, k)
            Mk = np.linalg.matrix_power(M, k)
            assert abs(est / rho - 1) < tol
            assert abs(lg - math.log(np.linalg.norm(Mk @ (B.T @ v0)) / np.linalg.norm(v0))) < 1e-11
            assert lg <= math.log(np.linalg.norm(Mk, 2)) + 1e-12
    S = np.array([[1.0, 20.0], [0.0, 1.0]]) / 2                     # shear: rho = 1/2, ||M^k|| = 10.02, 7.50, 3.13
    for k, gain in ((1, 10.024938), (3, 7.502083), (5, 3.125312)):
        Sk = np.linalg.matrix_power(S, k)
        vtop = np.linalg.svd(Sk)[2][0]
        assert abs(math.exp(F.power_rho(lambda v: S @ v, vtop, k)[1]) - gain) < 1e-6 and gain > 0.5 ** k
    d = 777                                                           # real dominant eigenvalue: converged branch
    Qd, _ = np.linalg.qr(np.random.default_rng(8).normal(size=(d, d)))
    D = np.append(0.9, np.geomspace(0.3, 0.01, d - 1))
    est, lg = F.power_rho(lambda v: Qd @ (D * (Qd.T @ v)), np.ones(d), 40)
    assert abs(est - 0.9) < 1e-13 and lg <= 40 * math.log(0.9) + 1e-12
    assert F.power_rho(lambda v: 0 * v, np.ones(3), 5) == (0.0, -math.inf)


def test_lyapunov_certificate_table_naive_cancellation_and_orbit():
    a = 0.6
    rows = {0.05: (0.1002, 0.0514, 0.4316), 0.1: (0.2017, 0.1060, 0.4666), 0.2: (0.4137, 0.2296, 0.5497),
            0.3: (0.6476, 0.3882, 0.6597), 0.4: (0.9181, 0.6574, 0.8418)}
    for th, (h, rm, q) in rows.items():
        m, s = abs(1 - a * math.cos(th)), a * math.sin(th)
        cert = F.lyapunov_certificate(m, s, a)
        assert np.allclose([cert["h"], cert["r_minus"], cert["q"]], [h, rm, q], atol=6e-5)
        r = cert["r_minus"]
        assert abs((1 - m) * (1 - math.sqrt(1 - cert["h"])) / a - r) < 1e-15                # naive form, h moderate
        assert abs(s + m * r + a * r * r / 2 - r) < 1e-15 and abs(cert["q"] - (1 - (1 - m) * math.sqrt(1 - h))) < 1e-4
        assert cert["gamma"] == cert["q"] ** 2
        u = math.sqrt(2) * np.array([math.cos(th), math.sin(th)])
        for k in range(60):                                          # circle map theta -> theta - 0.6 sin theta
            t = math.atan2(u[1], u[0])
            assert abs(t - th) <= r + 1e-14 and abs(t) <= cert["q"] ** k * r + 1e-14
            phi = -a * u[1] / math.sqrt(2)
            u = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]]) @ u
    assert F.lyapunov_certificate(abs(1 - a * math.cos(0.5)), a * math.sin(0.5), a) is None
    assert F.lyapunov_certificate(1.0, 0.1, 1.0) is None and F.lyapunov_certificate(0.5, 0.2, 0.0)["r_minus"] == 0.4
    m, s, L = 0.5, 1e-14, 1.0                                        # h -> 0: the textbook form loses its digits
    r = F.lyapunov_certificate(m, s, L)["r_minus"]
    h = 2 * L * s / (1 - m) ** 2
    exact = float(Fraction(s) / Fraction(1 - m) * (1 + Fraction(h) / 4 + Fraction(h) ** 2 / 8))
    assert abs(r / exact - 1) < 1e-15 and abs((s + m * r + L * r * r / 2) / r - 1) < 1e-15
    assert abs((1 - m) * (1 - math.sqrt(1 - h)) / L / exact - 1) > 1e-4
