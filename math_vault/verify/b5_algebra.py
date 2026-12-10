"""B5 exact algebra: Schatten-2p ladder nu_p, its adjoints/HVP, randomized probe certificates.

Conventions: G in R^{m x n}, A = G G^T (m x m, PSD), lambda_i = sigma_i^2, p = 2^(J+1) (J >= 0 squarings).
nu_p(G) = (tr A^p)^(1/(2p)) = ||G||_{S_2p}.

Ladder ("as executed"):  A_0 = G G^T,  A_{j+1} = A_j A_j  (j < J),  f = ||A_J||_F,  nu = f^(1/p).
Normalised ladder (overflow-safe): B_0 = A_0/s_0, B_{j+1} = B_j^2/t_j, log nu = (2^J log s_0 + sum 2^(J-1-j) log t_j)/p.
"""
from __future__ import annotations
import math
import numpy as np
from scipy import special, optimize


# ============================================================================ Task 1: ladder
def ladder_forward(G, J):
    """Plain repeated squaring. Returns nu and the tape [A_0..A_J], f."""
    A = [G @ G.T]
    for _ in range(J):
        A.append(A[-1] @ A[-1])
    f = np.linalg.norm(A[-1], "fro")
    p = 2 ** (J + 1)
    return f ** (1.0 / p), (A, f, p)


def ladder_vjp_generic(G, J, nubar=1.0):
    """Reverse sweep through the executed ladder using only local rules
    (Y = X X  ->  Xbar = Ybar X^T + X^T Ybar;  f = ||X||_F -> Xbar = fbar X/f;  A0 = G G^T -> Gbar = (A0bar + A0bar^T) G)."""
    nu, (A, f, p) = ladder_forward(G, J)
    fbar = nubar * (1.0 / p) * f ** (1.0 / p - 1.0)
    Ab = fbar * A[J] / f
    for j in range(J - 1, -1, -1):
        Ab = Ab @ A[j].T + A[j].T @ Ab
    return (Ab + Ab.T) @ G


def ladder_vjp_commuting(G, J, nubar=1.0):
    """Commuting-reverse sweep (exact-arithmetic identity Abar_j = 2 Abar_{j+1} A_j): one product per level,
    Gbar = nubar * nu^(1-2p) * (A_0 A_1 ... A_J) G   ( = nubar * nu^(1-2p) A^(p-1) G )."""
    nu, (A, f, p) = ladder_forward(G, J)
    P = A[J]
    for j in range(J - 1, -1, -1):
        P = P @ A[j]
    return nubar * nu ** (1 - 2 * p) * (P @ G)


def grad_closed_form(G, p):
    """nu_p^(1-2p) (G G^T)^(p-1) G via matrix_power (independent of the ladder)."""
    A = G @ G.T
    nu = np.trace(np.linalg.matrix_power(A, p)) ** (1.0 / (2 * p))
    return nu ** (1 - 2 * p) * np.linalg.matrix_power(A, p - 1) @ G


def grad_svd(G, p):
    """sum_i (sigma_i/nu_p)^(2p-1) u_i v_i^T."""
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    nu = np.sum(s ** (2 * p)) ** (1.0 / (2 * p))
    return (U * (s / nu) ** (2 * p - 1)) @ Vt


def ladder_jvp(G, J, Gdot):
    """Forward-mode tangent through the executed ladder: returns (nu, nudot)."""
    A = G @ G.T
    Ad = Gdot @ G.T + G @ Gdot.T
    for _ in range(J):
        A, Ad = A @ A, Ad @ A + A @ Ad
    f = np.linalg.norm(A, "fro")
    fd = np.sum(A * Ad) / f
    p = 2 ** (J + 1)
    return f ** (1.0 / p), (1.0 / p) * f ** (1.0 / p - 1.0) * fd


def _pow2_prescale(G):
    """Exact power-of-two scaling c with max|G/c| in [0.5, 1): nu(G) = c nu(G/c), grad nu 0-homogeneous."""
    e = math.frexp(float(np.max(np.abs(G))))[1]
    return math.ldexp(1.0, e)


def ladder_normalised(G, J):
    """Over/underflow-safe ladder (power-of-two prescale + per-step Frobenius normalisation).
    Returns log nu and tape (tape refers to the prescaled G/c)."""
    p = 2 ** (J + 1)
    c = _pow2_prescale(G)
    G = G / c
    A0 = G @ G.T
    s0 = np.linalg.norm(A0, "fro")
    B = [A0 / s0]
    t = []
    for j in range(J):
        Y = B[j] @ B[j]
        tj = np.linalg.norm(Y, "fro")
        t.append(tj)
        B.append(Y / tj)
    L = 2 ** J * math.log(s0) + sum(2 ** (J - 1 - j) * math.log(t[j]) for j in range(J))
    return L / p + math.log(c), (A0, s0, B, t, p, c)


def ladder_normalised_vjp(G, J, nubar=1.0):
    """Reverse sweep through the normalised ladder (projection rule for X -> X/||X||_F)."""
    lognu, (A0, s0, B, t, p, c) = ladder_normalised(G, J)
    G = G / c                      # grad is 0-homogeneous: Gbar(G) = Gbar'(G/c) with nu' = nu/c
    nu = math.exp(lognu) / c
    Lbar = nubar * nu / p
    Bb = np.zeros_like(B[-1])
    for j in range(J - 1, -1, -1):
        Bn = B[j + 1]
        Yb = (Bb - np.sum(Bb * Bn) * Bn + Lbar * 2 ** (J - 1 - j) * Bn) / t[j]
        Bb = Yb @ B[j] + B[j] @ Yb
    A0b = (Bb - np.sum(Bb * B[0]) * B[0] + Lbar * 2 ** J * B[0]) / s0
    return (A0b + A0b.T) @ G


def ladder_hvp(G, J, H):
    """Hessian-vector product D(grad nu_p)[H] by forward-over-commuting-reverse:
    grad = nu^(1-2p) P G,  P = A_0 A_1 ... A_J  (all A_j commute);
    D grad[H] = (1-2p) nu^(-2p) nudot P G + nu^(1-2p) (Pdot G + P H),  nudot = nu^(1-2p) <P G, H>.
    Pdot accumulated in the (non-commuting) order P_j = P_{j-1} A_j. Cost ~ 5 m^3-products per level."""
    p = 2 ** (J + 1)
    A = G @ G.T
    Ad = H @ G.T + G @ H.T
    P, Pd = A.copy(), Ad.copy()
    for _ in range(J):
        A, Ad = A @ A, Ad @ A + A @ Ad
        P, Pd = P @ A, Pd @ A + P @ Ad
    nu = np.trace(P @ (G @ G.T)) ** (1.0 / (2 * p))      # tr A^p
    PG = P @ G
    nud = nu ** (1 - 2 * p) * np.sum(PG * H)
    return (1 - 2 * p) * nu ** (-2 * p) * nud * PG + nu ** (1 - 2 * p) * (Pd @ G + P @ H)


def grad_complex_step(G, J, H, h=1e-30):
    """Complex-step directional derivative of the closed-form gradient (transpose, not conjugate)."""
    Gc = G + 1j * h * H
    p = 2 ** (J + 1)
    A = Gc @ Gc.T
    Ap = np.linalg.matrix_power(A, p - 1)
    nu = np.trace(Ap @ A) ** (1.0 / (2 * p))
    return (nu ** (1 - 2 * p) * Ap @ Gc).imag / h


def nu_complex_step(G, J, Gdot, h=1e-30):
    Gc = G + 1j * h * Gdot
    A = Gc @ Gc.T
    for _ in range(J):
        A = A @ A
    p = 2 ** (J + 1)
    return (np.sum(A * A) ** (1.0 / (2 * p))).imag / h        # ||A_J||_F^2 = sum A*A (holomorphic)


def surrogate_error(s, p):
    """Exact ||grad nu_p - u1 v1^T|| (spectral, Frobenius) from singular values s (s[0] simple top)."""
    s = np.sort(np.asarray(s, float))[::-1]
    g = s / s[0]
    S = np.sum(g ** (2 * p))
    r = g * S ** (-1.0 / (2 * p))
    w = r ** (2 * p - 1)
    e = w.copy(); e[0] = 1.0 - w[0]
    return float(np.max(np.abs(e))), float(np.sqrt(np.sum(e ** 2)))


def surrogate_bound(s, p, m=None):
    """max((1-1/(2p)) sum_{i>=2} g_i^(2p), g_2^(2p-1)) >= spectral error (proved)."""
    s = np.sort(np.asarray(s, float))[::-1]
    g = s / s[0]
    return float(max((1 - 1 / (2 * p)) * np.sum(g[1:] ** (2 * p)), g[1] ** (2 * p - 1) if len(g) > 1 else 0.0))


# ============================================================================ Task 2: probes
def beta_tail(eps, m):
    """delta(eps,m) = P((v1^T x)^2/||x||^2 < eps) = I_eps(1/2, (m-1)/2) (exact, x ~ N(0, I_m))."""
    if m == 1:
        return 0.0 if eps < 1 else 1.0
    return float(special.betainc(0.5, 0.5 * (m - 1), eps))


def beta_tail_mp(eps, m, dps=50):
    """I_eps(1/2,(m-1)/2) in mpmath via the positive-term series
    I_x(a,b) = x^a (1-x)^b / (a B(a,b)) * 2F1(a+b, 1; a+1; x)   (fast when (a+b) x < ~2)."""
    import mpmath as mp
    with mp.workdps(dps):
        a, b, x = mp.mpf(1) / 2, mp.mpf(m - 1) / 2, mp.mpf(eps)
        return x ** a * (1 - x) ** b / (a * mp.beta(a, b)) * mp.hyp2f1(a + b, 1, a + 1, x, maxterms=10 ** 6)


def beta_tail_bound(eps, m):
    """Proved: delta(eps, m) <= sqrt(2 eps m / pi) (all m >= 1); constant sharp as m -> inf, m eps -> 0."""
    return math.sqrt(2.0 * eps * m / math.pi)


def eps_for(delta, m):
    """Largest eps with I_eps(1/2,(m-1)/2) <= delta (exact Beta quantile)."""
    return float(special.betaincinv(0.5, 0.5 * (m - 1), delta))


def k_moment(f, delta, m):
    """Minimal k with eps^(-1/(2k)) <= f (sigma-overshoot of the moment certificate)."""
    eps = eps_for(delta, m)
    return max(1, math.ceil(math.log(1.0 / eps) / (2.0 * math.log(f)) - 1e-12))


def _log_cheb(n, x):
    """log T_n(x) for x >= 1."""
    y = n * np.arccosh(x)
    return y + np.log1p(np.exp(-2 * y)) - math.log(2.0)


def lanczos_g(k, eps):
    """g_k(eps) = sup_{0<s<1} [1 - s - (1-eps)/(eps T_{k-1}((1+s)/(1-s))^2)]  (proved: c^2 >= eps => xi_k >= g lambda_1).
    Returns (g, s_opt); g <= 0 means no certificate."""
    if k < 2:
        return -np.inf, None
    c = (1 - eps) / eps

    def phi(s):
        x = (1 + s) / (1 - s)
        return 1 - s - c * np.exp(-2 * _log_cheb(k - 1, x))
    ss = np.concatenate((np.logspace(-14, -0.0001, 4000),))
    ss = ss[ss < 1]
    v = phi(ss)
    i = int(np.argmax(v))
    lo, hi = ss[max(i - 1, 0)], ss[min(i + 1, len(ss) - 1)]
    r = optimize.minimize_scalar(lambda s: -phi(s), bounds=(lo, hi), method="bounded",
                                 options={"xatol": 1e-16 * max(lo, 1e-30)})
    sb = r.x if -r.fun > v[i] else ss[i]
    return float(phi(sb)), float(sb)


def k_lanczos(f, delta, m, kmax=100000):
    """Minimal Krylov dimension k with g_k(eps)^(-1/2) <= f."""
    eps = eps_for(delta, m)
    target = f ** -2
    lo, hi = 2, 2
    while lanczos_g(hi, eps)[0] < target:
        lo, hi = hi, hi * 2
        if hi > kmax:
            return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if lanczos_g(mid, eps)[0] >= target:
            hi = mid
        else:
            lo = mid
    return hi if lanczos_g(lo, eps)[0] < target else lo


def kw_lanczos_f(k, delta, m):
    """Literature (KW92): P(xi_k < (1-s) l1) <= 1.648 sqrt(m) exp(-sqrt(s)(2k-1))  ->  sigma-overshoot."""
    s = (math.log(1.648 * math.sqrt(m) / delta) / (2 * k - 1)) ** 2
    return (1 - s) ** -0.5 if s < 1 else math.inf


def kw_power_f(k, delta, m):
    """Literature (KW92): P(xi_k^pow < (1-s) l1) <= 0.824 sqrt(m) (1-s)^(k-1/2)."""
    s = 1 - (delta / (0.824 * math.sqrt(m))) ** (1 / (k - 0.5))
    return (1 - s) ** -0.5 if s < 1 else math.inf


def dixon_f(k, delta, m):
    """Dixon83 moment form P(l1 > theta*theta_k) <= 0.8 sqrt(m) theta^(-k/2) -> sigma-overshoot (0.8 sqrt m/delta)^(1/k)."""
    return (0.8 * math.sqrt(m) / delta) ** (1.0 / k)


# ---- estimators (as executed on G)
def moment_probe(G, x, k):
    """theta_k = (x^T A^k x / x^T x)^(1/k) with k half-steps (each one product with G or G^T, 2mn flops).
    Returns theta_k (<= lambda_1 deterministically)."""
    y = x / np.linalg.norm(x)
    # x^T (G G^T)^k x = || w ||^2  where w = (G^T G)^... alternate: apply G^T, G, G^T, ...  k times total in pairs
    h, odd = divmod(k, 2)
    for _ in range(h):
        y = G @ (G.T @ y)          # A y  (two half-steps)
    if odd:
        val = np.dot(G.T @ y, G.T @ y)   # x^T A^(2h+1) x = ||G^T A^h x||^2
    else:
        val = np.dot(y, y)              # x^T A^(2h) x = ||A^h x||^2
    return val ** (1.0 / k)


def lanczos_ritz(A_apply, x, k):
    """k-step Lanczos (full reorthogonalisation) on SPD operator; returns the largest Ritz value (<= lambda_1)."""
    m = x.shape[0]
    Q = np.zeros((m, k))
    al = np.zeros(k); be = np.zeros(k)
    q = x / np.linalg.norm(x)
    for j in range(k):
        Q[:, j] = q
        w = A_apply(q)
        al[j] = q @ w
        w = w - Q[:, :j + 1] @ (Q[:, :j + 1].T @ w)
        w = w - Q[:, :j + 1] @ (Q[:, :j + 1].T @ w)
        be[j] = np.linalg.norm(w)
        if be[j] < 1e-300 or j == k - 1:
            break
        q = w / be[j]
    jj = j + 1
    T = np.diag(al[:jj]) + np.diag(be[:jj - 1], 1) + np.diag(be[:jj - 1], -1)
    return float(np.linalg.eigvalsh(T)[-1])


def lanczos_ritz_batched(lam, X, k):
    """Batched Lanczos on diag(lam) for columns of X (m x S); returns largest Ritz values (S,)."""
    m, S = X.shape
    Q = np.zeros((k, m, S))
    al = np.zeros((k, S)); be = np.zeros((k, S))
    q = X / np.linalg.norm(X, axis=0)
    for j in range(k):
        Q[j] = q
        w = lam[:, None] * q
        al[j] = np.sum(q * w, 0)
        for _ in range(2):
            co = np.einsum("jms,ms->js", Q[:j + 1], w)
            w = w - np.einsum("jms,js->ms", Q[:j + 1], co)
        be[j] = np.linalg.norm(w, axis=0)
        q = w / np.maximum(be[j], 1e-300)
    T = np.zeros((S, k, k))
    idx = np.arange(k)
    T[:, idx, idx] = al.T
    T[:, idx[:-1], idx[1:]] = be[:-1].T
    T[:, idx[1:], idx[:-1]] = be[:-1].T
    return np.linalg.eigvalsh(T)[:, -1]


# ============================================================================ costs
def flops_ladder(m, n, J):
    """Gram 2 m^2 n + J squarings 2 m^3 + Frobenius 2 m^2 (lead convention, full GEMM)."""
    return 2 * m * m * n + 2 * m ** 3 * J + 2 * m * m


def J_ladder(f, m):
    """Minimal J >= 0 with m^(1/(2p)) <= f, p = 2^(J+1)."""
    p_needed = math.log(m) / (2 * math.log(f))
    J = max(0, math.ceil(math.log2(max(p_needed, 1e-300))) - 1)
    while m ** (1.0 / (2 * 2 ** (J + 1))) > f * (1 + 1e-15):
        J += 1
    return J


def flops_moment(m, n, k):
    return 2 * m * n * k + 3 * m


def flops_lanczos(m, n, k):
    """k operator applications (4mn) + 2 CGS passes (2 * 4 m j at step j) + O(k^3)."""
    return 4 * m * n * k + 4 * m * k * (k + 1) + 10 * k ** 3


# ============================================================================ Task 3: bracket
def certified_bracket(G, J=None, k=None, delta=None, rng=None, mode="deterministic"):
    """Returns dict(l0, u0, rho_cert, certified, ...).

    mode="deterministic": u0 = nu_p (ladder, J squarings, p = 2^(J+1)); l0 = max((x^T A^p x/x^T x)^(1/(2p)),
        u0 m^(-1/(2p))) with x Gaussian and A^p x obtained from the stored A_J (2 m^2 extra flops).
        CERTIFIED (exact arithmetic, every input, every x): l0 <= sigma_1 <= u0.
        Probability enters only the size of u0/l0:  P(u0/l0 > F_p eps^(-1/(2p))) <= I_eps(1/2,(m-1)/2), F_p = nu_p/sigma_1.
    mode="probe": k G-products; l0 = theta_k^(1/2) (certified lower), u0 = l0 eps^(-1/(2k)), eps = Beta quantile(delta).
        CERTIFIED: l0 <= sigma_1 always; sigma_1 <= u0 with probability >= 1 - delta; u0/l0 = eps^(-1/(2k)) a priori.
    """
    rng = np.random.default_rng() if rng is None else rng
    m = G.shape[0]
    x = rng.standard_normal(m)
    if mode == "deterministic":
        p = 2 ** (J + 1)
        A = G @ G.T
        for _ in range(J):
            A = A @ A
        u0 = np.linalg.norm(A, "fro") ** (1.0 / p)
        Ax = A @ x
        l_probe = (np.dot(Ax, Ax) / np.dot(x, x)) ** (1.0 / (2 * p))
        l0 = max(l_probe, u0 * m ** (-1.0 / (2 * p)))
        return dict(l0=l0, u0=u0, rho_ratio=l0 / u0, certified="deterministic", p=p)
    eps = eps_for(delta, m)
    l0 = math.sqrt(moment_probe(G, x, k))
    u0 = l0 * eps ** (-1.0 / (2 * k))
    return dict(l0=l0, u0=u0, rho_ratio=l0 / u0, certified=f"probability>=1-{delta:g}", k=k, eps=eps)
