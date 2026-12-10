"""Gate-2 machine verification for THM-F6 — certified extrapolation for RMS-normalised tanh loops (impl/f6_*).

Merged by coordinator math-swarm-3-stochastic-dynamical from self-contained part files (sources in the PART banners).
Theory part: Lipschitz constants (sympy, 80-digit mpmath, complex step, finite differences), certified m tiers,
one-step and p-step certificates; implementation part: m an upper bound vs dense SVD, L dominates sampled slopes,
diverging instances never certified, certified claims checked against long iterations and the dense M.
Run: pytest -q verify/test_thm_f6_extrapolation_certificate.py
"""
from __future__ import annotations


# ====================================================================================================
# PART [f6t]  (merged from scratch/coord-3/wave5/f6/test_f6_certificate.py)
# ====================================================================================================
"""F6: certified extrapolation bounds for RMS-normalised loops (self-contained; helpers _f6_*, tests test_f6_*).

Checks: constants (sympy + 80-digit mpmath), D^2 Pi formula and norm, analytic D^2 Phi vs complex step (< 1e-11), the
Lipschitz bound of Theorem 1 vs finite differences (incl. kappa(W1) = 1e8, saturated units), Theorem 1' (pre-norm),
the Lanczos certificate (Beta tail + Chebyshev bound at 80 digits, coverage), the one-step and p-step certificates on
planted blocks against the true fixed point, the Landau trade-off and its counterexample.
"""
import math

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.special import betainc, betaincinv

_F6_C2 = 4.0 / (3.0 * math.sqrt(3.0))
_F6_CPI2 = 2.0 / math.sqrt(3.0)
_F6_ZSTAR = math.atanh(1.0 / math.sqrt(3.0))


# ------------------------------------------------------------------------------------------------ helpers
def _f6_gdist(u, v):
    return 2.0 * math.sqrt(u.size) * math.atan2(float(np.linalg.norm(u - v)), float(np.linalg.norm(u + v)))


def _f6_geo(u, t, tau):
    rho = math.sqrt(u.size)
    return u * math.cos(tau / rho) + rho * t * math.sin(tau / rho)


def _f6_tproj(u, v):
    return v - u * (u @ v) / (u @ u)


def _f6_t2(z):
    t = np.tanh(z)
    return -2.0 * t * (1.0 - t * t)


def _f6_tau(zbar, rad):
    lo, hi = zbar - rad, zbar + rad
    hit = ((lo <= _F6_ZSTAR) & (_F6_ZSTAR <= hi)) | ((lo <= -_F6_ZSTAR) & (-_F6_ZSTAR <= hi))
    return np.where(hit, _F6_C2, np.maximum(np.abs(_f6_t2(lo)), np.abs(_f6_t2(hi))))


class _F6Block:
    def __init__(self, W1, b1, W2, b2):
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, b2
        self.r, self.d = W1.shape

    def F(self, u):
        return self.W2 @ np.tanh(self.W1 @ u + self.b1) + self.b2

    def phi(self, u):
        y = u + self.F(u)
        return math.sqrt(self.d) * y / np.sqrt(np.sum(y * y))      # analytic in y (complex step)

    def jac_phi(self, u):
        z = self.W1 @ u + self.b1
        y = u + self.W2 @ np.tanh(z) + self.b2
        n = np.sqrt(np.sum(y * y))
        A = np.eye(self.d) + self.W2 @ ((1 - np.tanh(z) ** 2)[:, None] * self.W1)
        return math.sqrt(self.d) / n * (A - np.outer(y / n, (y / n) @ A))

    def d2phi(self, u, t):
        """Analytic D^2 Phi(u)[t] = D^2 Pi(y)[A t, A .] + DPi(y) W2 diag(tanh''(z) (W1 t)) W1."""
        d = self.d
        z = self.W1 @ u + self.b1
        y = u + self.W2 @ np.tanh(z) + self.b2
        n = float(np.linalg.norm(y))
        yh = y / n
        A = np.eye(d) + self.W2 @ ((1 - np.tanh(z) ** 2)[:, None] * self.W1)
        w = A @ t
        aw = yh @ w
        # D^2 Pi(y)[w, v] = (sqrt d/|y|^2)(-(yh.w)(I - 3 yh yh^T) v - w (yh.v) - yh (w.v))
        D2 = math.sqrt(d) / n ** 2 * (-aw * (np.eye(d) - 3 * np.outer(yh, yh)) - np.outer(w, yh) - np.outer(yh, w))
        DJ = self.W2 @ ((_f6_t2(z) * (self.W1 @ t))[:, None] * self.W1)
        return D2 @ A + math.sqrt(d) / n * (DJ - np.outer(yh, yh @ DJ))

    def kappa(self, u):
        P = np.eye(self.d) - np.outer(u, u) / (u @ u)
        return float(np.linalg.svd(self.jac_phi(u) @ P, compute_uv=False)[0])

    def ops(self, u):
        z = self.W1 @ u + self.b1
        D = 1 - np.tanh(z) ** 2
        y = u + self.W2 @ np.tanh(z) + self.b2
        ny = float(np.linalg.norm(y))
        yh, uh, c0 = y / ny, u / np.linalg.norm(u), math.sqrt(self.d) / ny

        def K(v):
            v = v - uh * (uh @ v)
            w = v + self.W2 @ (D * (self.W1 @ v))
            return c0 * (w - yh * (yh @ w))

        def Kt(w):
            w = w - yh * (yh @ w)
            v = w + self.W1.T @ (D * (self.W2.T @ w))
            return c0 * (v - uh * (uh @ v))

        return K, Kt


def _f6_planted(d, r, g, c, beta=0.0, seed=0, bscale=0.3):
    rng = np.random.default_rng(seed)
    W1 = rng.standard_normal((r, d)) / math.sqrt(d)
    b1 = bscale * rng.standard_normal(r)
    W2 = g * rng.standard_normal((d, r)) / math.sqrt(r) - beta * W1.T
    us = rng.standard_normal(d)
    us *= math.sqrt(d) / np.linalg.norm(us)
    return _F6Block(W1, b1, W2, c * us - W2 @ np.tanh(W1 @ us + b1)), us


def _f6_adversarial(d, r, seed=0):
    """kappa(W1) = 1e8, saturated pre-activations, large W2."""
    rr = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rr.standard_normal((r, r)))
    V, _ = np.linalg.qr(rr.standard_normal((d, r)))
    W1 = 3.0 * U @ np.diag(np.logspace(0, -8, r)) @ V.T
    b1 = 2.5 * rr.standard_normal(r)
    W2 = 2.0 * rr.standard_normal((d, r)) / math.sqrt(r)
    us = rr.standard_normal(d)
    us *= math.sqrt(d) / np.linalg.norm(us)
    return _F6Block(W1, b1, W2, 1.5 * us - W2 @ np.tanh(W1 @ us + b1)), us


def _f6_consts(blk):
    n1, n2 = float(np.linalg.norm(blk.W1, 2)) * (1 + 1e-12), float(np.linalg.norm(blk.W2, 2)) * (1 + 1e-12)
    return dict(n1=n1, n2=n2, om=np.linalg.norm(blk.W1, axis=1), a=1 + n1 * n2,
                erad=n2 * (math.sqrt(blk.r) + float(np.linalg.norm(blk.b1))) + float(np.linalg.norm(blk.b2)))


def _f6_L(blk, ubar, R, wc):
    """Theorem 1: L(R) = sqrt(d)/y_lo n2 n1 T(R) + CPI2 sqrt(d) a^2/y_lo^2 + erad/(sqrt(d) y_lo)."""
    d = blk.d
    zbar = blk.W1 @ ubar + blk.b1
    ylo = float(np.linalg.norm(ubar + blk.F(ubar))) - wc["a"] * R
    if ylo <= 0:
        return math.inf
    T = float(np.max(wc["om"] * _f6_tau(zbar, wc["om"] * R)))
    return (math.sqrt(d) / ylo * wc["n2"] * wc["n1"] * T + _F6_CPI2 * math.sqrt(d) * wc["a"] ** 2 / ylo ** 2
            + wc["erad"] / (math.sqrt(d) * ylo))


def _f6_cheb(n, x):
    v = n * math.acosh(x)
    return math.cosh(v) if v < 700 else math.inf


def _f6_lanczos_factor(k, eps, grid=2000):
    best = 0.0
    for s in np.linspace(1e-6, 0.999, grid):
        T = _f6_cheb(k - 1, (1 + s) / (1 - s))
        best = max(best, 1 - s - ((1 - eps) / (eps * T * T) if math.isfinite(T) else 0.0))
    return math.inf if best <= 0 else 1 / best


def _f6_lanczos_top(apply, x, k):
    Q = np.zeros((k, x.size))
    al, be = [], []
    q = x / np.linalg.norm(x)
    for j in range(k):
        Q[j] = q
        w = apply(q)
        al.append(float(q @ w))
        for _ in range(2):
            w = w - Q[: j + 1].T @ (Q[: j + 1] @ w)
        b = float(np.linalg.norm(w))
        if j == k - 1 or b <= 1e-14 * max(abs(al[-1]), 1e-300):
            break
        be.append(b)
        q = w / b
    n = len(al)
    T = np.diag(al) + np.diag(be[: n - 1], 1) + np.diag(be[: n - 1], -1)
    return float(np.linalg.eigvalsh(T)[-1])


def _f6_m_lanczos(blk, ubar, k=32, delta=1e-9, seed=0):
    K, Kt = blk.ops(ubar)
    x = np.random.default_rng(seed).standard_normal(blk.d)
    x = _f6_tproj(ubar, x)
    xi = _f6_lanczos_top(lambda v: Kt(K(v)), x, k)
    F = _f6_lanczos_factor(k, float(betaincinv(0.5, 0.5 * (blk.d - 2), delta)))
    return math.sqrt(xi * F * (1 + 1e-10)), math.sqrt(max(xi, 0) * (1 - 1e-10))


def _f6_certify(blk, u_prev, u_last, m, wc):
    s = _f6_gdist(u_prev, u_last)
    if not 0 <= m < 1:
        return None
    R = s / (1 - m)
    for _ in range(40):
        L = _f6_L(blk, u_prev, R, wc)
        h = 2 * L * s / (1 - m) ** 2
        if not h < 1:
            return None
        r = 2 * s / ((1 - m) * (1 + math.sqrt(1 - h)))
        if r <= R:
            return dict(s=s, L=L, h=h, r=r, q=m + L * r)
        R = r * (1 + 1e-12)
    return None


def _f6_traj(blk, P, seed):
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(blk.d)
    u *= math.sqrt(blk.d) / np.linalg.norm(u)
    tr = [u]
    for _ in range(P):
        tr.append(blk.phi(tr[-1]))
    return tr


def _f6_M(blk, us):
    return blk.jac_phi(us) @ (np.eye(blk.d) - np.outer(us, us) / blk.d)


# ------------------------------------------------------------------------------------------------ constants
def test_f6_constants_sympy_mpmath():
    z = sp.symbols("z", real=True)
    t2 = sp.diff(sp.tanh(z), z, 2)
    zs = sp.atanh(1 / sp.sqrt(3))
    assert sp.simplify(sp.diff(t2, z).subs(z, zs).rewrite(sp.exp)) == 0
    assert sp.simplify(sp.Abs(t2.subs(z, zs)) - sp.Rational(4, 3) / sp.sqrt(3)) == 0
    # 80 digits: |tanh''| peak and global max (grid + local refinement)
    mp.mp.dps = 80
    f = lambda x: -2 * mp.tanh(x) * mp.sech(x) ** 2
    zz = mp.findroot(lambda x: mp.diff(f, x), 0.6)
    assert abs(zz - mp.atanh(1 / mp.sqrt(3))) < mp.mpf(10) ** -70
    assert abs(abs(f(zz)) - mp.mpf(4) / (3 * mp.sqrt(3))) < mp.mpf(10) ** -70
    assert max(abs(f(mp.mpf(i) / 100)) for i in range(-800, 801)) <= mp.mpf(4) / (3 * mp.sqrt(3))
    # CPI2^2 = max_{s in [0,1]} s^2 + 4 s (1 - s) = 4/3 at s = 2/3
    s = sp.symbols("s")
    g = s ** 2 + 4 * s * (1 - s)
    assert sp.solve(sp.diff(g, s), s) == [sp.Rational(2, 3)] and g.subs(s, sp.Rational(2, 3)) == sp.Rational(4, 3)
    mp.mp.dps = 15


def test_f6_d2pi_symbolic_and_norm():
    y1, y2, y3, w1, w2, w3, v1, v2, v3 = sp.symbols("y1:4 w1:4 v1:4", real=True)
    y, w, v = sp.Matrix([y1, y2, y3]), sp.Matrix([w1, w2, w3]), sp.Matrix([v1, v2, v3])
    n = sp.sqrt(y.dot(y))
    Pi = sp.sqrt(3) * y / n
    D2 = sp.Matrix([sum(sp.diff(Pi[i], y[a], y[b]) * w[a] * v[b] for a in range(3) for b in range(3)) for i in range(3)])
    yh = y / n
    form = sp.sqrt(3) / n ** 2 * (-(yh.dot(w)) * (v - 3 * yh * yh.dot(v)) - w * yh.dot(v) - yh * w.dot(v))
    vals = {y1: sp.Rational(3, 7), y2: -sp.Rational(5, 4), y3: sp.Rational(2, 3), w1: 1, w2: -2, w3: sp.Rational(1, 2),
            v1: sp.Rational(-3, 5), v2: 1, v3: 2}
    assert max(abs(float((D2 - form)[i].subs(vals))) for i in range(3)) < 1e-14
    # numeric: sup_{|w|=|v|=1} |D^2(y/|y|)[w,v]| = 2/sqrt 3 at |y| = 1 (Banach: attained on the diagonal)
    rng = np.random.default_rng(0)
    d = 6
    yh = np.eye(d)[0]
    B = lambda a, b: -yh * (a[1:] @ b[1:]) - a[0] * np.r_[0, b[1:]] - b[0] * np.r_[0, a[1:]]
    best = 0
    for _ in range(4000):
        a, b = rng.standard_normal(d), rng.standard_normal(d)
        best = max(best, np.linalg.norm(B(a / np.linalg.norm(a), b / np.linalg.norm(b))))
    th = math.acos(math.sqrt(1 / 3))           # |w_perp|^2 = 2/3
    a = np.r_[math.cos(th), math.sin(th), np.zeros(d - 2)]
    assert abs(np.linalg.norm(B(a, a)) - _F6_CPI2) < 1e-14 and best <= _F6_CPI2 + 1e-12


def test_f6_d2phi_complex_step():
    for blk, us in (_f6_planted(9, 4, 0.7, 0.5, 0.3, seed=1), _f6_adversarial(10, 5, seed=2)):
        rng = np.random.default_rng(3)
        for _ in range(3):
            u = us + 0.3 * rng.standard_normal(blk.d)
            t = rng.standard_normal(blk.d)
            h = 1e-30
            cs = np.imag(blk.jac_phi(u + 1j * h * t)) / h
            an = blk.d2phi(u, t)
            assert np.max(np.abs(cs - an)) <= 1e-11 * max(1.0, np.max(np.abs(an)))


# ------------------------------------------------------------------------------------------------ Theorem 1
def test_f6_tau_sup_exact():
    rng = np.random.default_rng(4)
    zb, rad = 3 * rng.standard_normal(200), np.abs(rng.standard_normal(200))
    tau = _f6_tau(zb, rad)
    grid = np.linspace(-1, 1, 4001)
    brute = np.max(np.abs(_f6_t2(zb[:, None] + rad[:, None] * grid[None, :])), axis=1)
    assert np.all(tau >= brute - 1e-15) and np.max(tau - brute) < 1e-6


def test_f6_lipschitz_bound_vs_fd():
    """|d kappa/d tau| <= L(R) along geodesics in C_R, random and worst-unit-aligned directions."""
    rng = np.random.default_rng(5)
    cases = [_f6_planted(32, 8, 0.25, 1.0, seed=11), _f6_planted(32, 8, 0.5, 0.5, 0.5, seed=12),
             _f6_adversarial(32, 8, seed=13)]
    R = 0.05
    for blk, us in cases:
        wc = _f6_consts(blk)
        L = _f6_L(blk, us, R, wc)
        worst = 0.0
        for trial in range(16):
            t0 = _f6_tproj(us, rng.standard_normal(blk.d))
            u = _f6_geo(us, t0 / np.linalg.norm(t0), R * rng.uniform())
            z = blk.W1 @ u + blk.b1
            i = int(np.argmax(wc["om"] * np.abs(_f6_t2(z)))) if trial % 2 else int(rng.integers(blk.r))
            t = _f6_tproj(u, blk.W1[i] if trial % 4 != 3 else rng.standard_normal(blk.d))
            t /= np.linalg.norm(t)
            # operator derivative through the analytic second derivative (dominates |d kappa|)
            P = np.eye(blk.d) - np.outer(u, u) / blk.d
            op = np.linalg.norm(blk.d2phi(u, t) @ P, 2) + np.linalg.norm(blk.jac_phi(u) @ u) / blk.d
            hh = 1e-5
            fd = abs(blk.kappa(_f6_geo(u, t, hh)) - blk.kappa(_f6_geo(u, t, -hh))) / (2 * hh)
            assert fd <= op * (1 + 1e-5) + 1e-8
            worst = max(worst, op)
        assert worst <= L, (worst, L)


def test_f6_lipschitz_prenorm():
    rng = np.random.default_rng(6)
    blk, _ = _f6_adversarial(24, 6, seed=7)
    wc = _f6_consts(blk)
    d = blk.d

    def DG(x):
        n = float(np.linalg.norm(x))
        u = math.sqrt(d) * x / n
        z = blk.W1 @ u + blk.b1
        J = blk.W2 @ ((1 - np.tanh(z) ** 2)[:, None] * blk.W1)
        return np.eye(d) + J @ (math.sqrt(d) / n * (np.eye(d) - np.outer(x, x) / n ** 2))

    for rho_lo in (0.5, 1.0, 2.0):
        Lpre = wc["n1"] * wc["n2"] * (_F6_C2 * float(np.max(wc["om"])) + _F6_CPI2 / math.sqrt(d)) / rho_lo ** 2
        worst = 0.0
        for _ in range(40):
            x = rng.standard_normal(d)
            x *= rho_lo * math.sqrt(d) * (1 + 0.5 * rng.uniform()) / np.linalg.norm(x)
            e = rng.standard_normal(d)
            x2 = x + 1e-4 * e / np.linalg.norm(e)
            worst = max(worst, np.linalg.norm(DG(x2) - DG(x), 2) / np.linalg.norm(x2 - x))
        assert worst <= Lpre


# ------------------------------------------------------------------------------------------------ certified m
def test_f6_beta_tail_and_chebyshev_mpmath():
    # Thm 2.2 (B5): I_eps(1/2, (n-1)/2) <= sqrt(2 eps n/pi), checked at 80 digits and against scipy
    mp.mp.dps = 80
    for n in (16, 255, 4095):
        for eps in (mp.mpf("1e-6"), mp.mpf("1e-20")):
            tail = mp.betainc(mp.mpf(1) / 2, mp.mpf(n - 1) / 2, 0, eps, regularized=True)
            assert tail <= mp.sqrt(2 * eps * n / mp.pi)
            assert abs(float(tail) - betainc(0.5, 0.5 * (n - 1), float(eps))) <= 1e-12 * float(tail)
    # Thm 2.4 (B5): xi_k >= lam1 [1 - s - (1-c^2)/(c^2 T_{k-1}((1+s)/(1-s))^2)], exact Krylov at 80 digits
    rng = np.random.default_rng(8)
    n, k = 14, 5
    lam = [mp.mpf(1)] + [mp.mpf(float(v)) for v in np.sort(rng.uniform(0, 0.97, n - 1))[::-1]]
    x = [mp.mpf(float(v)) for v in rng.standard_normal(n)]
    x[0] = mp.mpf("1e-3")
    c2 = x[0] ** 2 / sum(xi ** 2 for xi in x)
    Kry = mp.matrix(n, k)
    for j in range(k):
        for i in range(n):
            Kry[i, j] = lam[i] ** j * x[i]
    Q, _ = mp.qr(Kry)
    Q = Q[:, :k]
    T = Q.T * mp.diag(lam) * Q
    xi = max(mp.eigsy(T)[0])
    for s in (mp.mpf("0.05"), mp.mpf("0.2"), mp.mpf("0.5")):
        Tc = mp.cosh((k - 1) * mp.acosh((1 + s) / (1 - s)))
        assert xi >= lam[0] * (1 - s - (1 - c2) / (c2 * Tc ** 2)) - mp.mpf(10) ** -60
    assert xi <= lam[0]
    mp.mp.dps = 15


def test_f6_lanczos_m_bracket():
    """m_low <= kappa(ubar) <= m_hat over seeds (d = 48), and m_hat/kappa <= sqrt(F) (1 + tiny)."""
    blk, us = _f6_planted(48, 12, 0.5, 1.0, seed=21)
    tr = _f6_traj(blk, 10, 3)
    for seed in range(12):
        u = tr[seed % 10]
        kap = blk.kappa(u)
        mh, ml = _f6_m_lanczos(blk, u, k=12, delta=1e-6, seed=seed)
        assert ml <= kap * (1 + 1e-12) and kap <= mh
        F = _f6_lanczos_factor(12, float(betaincinv(0.5, 0.5 * (blk.d - 2), 1e-6)))
        assert mh <= kap * math.sqrt(F) * (1 + 1e-9)


def test_f6_lanczos_coverage_adversarial_start():
    """Coverage of the probabilistic bound: delta = 0.05 on a spectrum built to defeat short Krylov spaces."""
    n, k, delta = 200, 4, 0.05
    lam = np.r_[1.0, np.linspace(0.0, 0.9, n - 1)]
    F = _f6_lanczos_factor(k, float(betaincinv(0.5, 0.5 * (n - 1), delta)))
    rng = np.random.default_rng(9)
    fails = raw = 0
    trials = 400
    for _ in range(trials):
        xi = _f6_lanczos_top(lambda v: lam * v, rng.standard_normal(n), k)
        fails += xi * F < lam[0]
        raw += xi < 0.99 * lam[0]
    assert fails / trials <= delta and raw / trials > 0.5          # the factor F does real work
    # Kuczynski-Wozniakowski factor (cited): eps = (ln(1.648 sqrt(n)/delta)/(2k-1))^2; same coverage requirement
    k2 = 12
    e_kw = (math.log(1.648 * math.sqrt(n) / delta) / (2 * k2 - 1)) ** 2
    assert e_kw < 1
    fails_kw = sum(_f6_lanczos_top(lambda v: lam * v, rng.standard_normal(n), k2) / (1 - e_kw) < lam[0]
                   for _ in range(trials))
    assert fails_kw / trials <= delta


# ------------------------------------------------------------------------------------------------ certificates
def test_f6_certificate_planted_contains_fixed_point():
    blk, us = _f6_planted(64, 16, 0.25, 1.0, seed=31)
    wc = _f6_consts(blk)
    tr = _f6_traj(blk, 60, 5)
    M = _f6_M(blk, us)
    nM = float(np.linalg.norm(M, 2))
    hits = 0
    for P in (16, 24, 32, 40):
        kap = blk.kappa(tr[P - 1])
        mh, _ = _f6_m_lanczos(blk, tr[P - 1], k=24, delta=1e-9, seed=P)
        for m in (kap * (1 + 1e-12), mh):
            c = _f6_certify(blk, tr[P - 1], tr[P], m, wc)
            if c is None:
                continue
            hits += 1
            assert _f6_gdist(tr[P - 1], us) <= c["r"]                    # fixed point inside the certified cap
            assert nM <= c["q"] < 1                                       # ||M|| <= q
            for k in range(0, 60 - P):
                assert _f6_gdist(tr[P - 1 + k], us) <= c["q"] ** k * c["r"] * (1 + 1e-9) + 1e-12
    assert hits >= 4


def test_f6_certificate_rejects():
    blk, us = _f6_planted(32, 8, 0.25, 1.0, seed=41)
    wc = _f6_consts(blk)
    tr = _f6_traj(blk, 3, 1)
    assert _f6_certify(blk, tr[1], tr[2], 1.0, wc) is None                 # m >= 1
    assert _f6_certify(blk, tr[1], tr[2], 0.5, wc) is None                 # early iterate: h >= 1
    s = _f6_gdist(tr[1], tr[2])
    assert 2 * _f6_L(blk, tr[1], s, wc) * s / 0.25 >= 1


def test_f6_pstep_certificate_nonnormal():
    """||M|| ~ 1 (one-step impossible after Lanczos inflation) but p = 4 certifies: rho(M), ||M||, ||M^4|| bounded."""
    blk, us = _f6_planted(64, 16, 0.5, 1.0, seed=51)
    wc = _f6_consts(blk)
    M = _f6_M(blk, us)
    nM, rho = float(np.linalg.norm(M, 2)), float(max(abs(np.linalg.eigvals(M))))
    M4 = float(np.linalg.norm(np.linalg.matrix_power(M, 4), 2))
    p, P = 4, 44
    tr = _f6_traj(blk, P + 30, 6)
    seg = tr[P - p: P + 1]
    m1 = [blk.kappa(u) * (1 + 1e-12) for u in seg[:p]]
    G = np.eye(blk.d)
    for u in seg[:p]:
        G = blk.jac_phi(u) @ (np.eye(blk.d) - np.outer(u, u) / blk.d) @ G
    mp_ = float(np.linalg.norm(G, 2)) * (1 + 1e-12)
    s_p, s_1 = _f6_gdist(seg[0], seg[p]), _f6_gdist(seg[0], seg[1])
    R = max(s_p / (1 - mp_), m1[0] * s_p / (1 - mp_) + s_1)
    cert = None
    for _ in range(60):
        Rj, Ls, Lam = R, [], []
        for j in range(p):
            Ls.append(_f6_L(blk, seg[j], Rj, wc))
            Lam.append(m1[j] + Ls[-1] * Rj)
            Rj *= Lam[-1]
        Lp = sum(Ls[j] * np.prod(Lam[j + 1:]) * np.prod(Lam[:j]) ** 2 for j in range(p))
        h = 2 * Lp * s_p / (1 - mp_) ** 2
        assert h < 1
        r = 2 * s_p / ((1 - mp_) * (1 + math.sqrt(1 - h)))
        need = max(r, Lam[0] * r + s_1)
        assert need < (1 - mp_) * (1 + math.sqrt(1 - h)) / Lp
        if need <= R:
            cert = dict(r=r, qp=mp_ + Lp * r, nMub=m1[0] + Ls[0] * r)
            break
        R = need * (1 + 1e-12)
    assert cert is not None
    assert _f6_gdist(seg[0], us) <= cert["r"]
    assert M4 <= cert["qp"] < 1 and rho <= cert["qp"] ** 0.25 and nM <= cert["nMub"]
    for a in range(1, 7):
        assert _f6_gdist(tr[P - p + a * p], us) <= cert["qp"] ** a * cert["r"] * (1 + 1e-9) + 1e-12
    # shared variant: one bound m0 >= kappa(seg[0]); Lam_j = m0 + L^(0)(R_j + e_j)(R_j + e_j), e_j = dist(seg[0], seg[j])
    e = [_f6_gdist(seg[0], seg[j]) for j in range(p)]
    R, ok = max(s_p / (1 - mp_), m1[0] * s_p / (1 - mp_) + s_1), False
    for _ in range(60):
        Rj, Ls, Lam = R, [], []
        for j in range(p):
            Ls.append(_f6_L(blk, seg[j], Rj, wc))
            Lam.append(m1[0] + (_f6_L(blk, seg[0], Rj + e[j], wc) * (Rj + e[j]) if j else Ls[0] * Rj))
            assert Lam[-1] >= max(blk.kappa(_f6_geo(seg[j], _f6_tproj(seg[j], np.eye(blk.d)[i]) /
                                  np.linalg.norm(_f6_tproj(seg[j], np.eye(blk.d)[i])), Rj)) for i in range(3))
            Rj *= Lam[-1]
        Lp = sum(Ls[j] * np.prod(Lam[j + 1:]) * np.prod(Lam[:j]) ** 2 for j in range(p))
        h = 2 * Lp * s_p / (1 - mp_) ** 2
        r = 2 * s_p / ((1 - mp_) * (1 + math.sqrt(1 - h)))
        need = max(r, Lam[0] * r + s_1)
        if need <= R:
            ok = M4 <= mp_ + Lp * r < 1
            break
        R = need * (1 + 1e-12)
    assert ok


# ------------------------------------------------------------------------------------------------ trade-off
def test_f6_landau_tradeoff_and_counterexample():
    # Landau on an interval: |phi| <= A, |phi''| <= B on [-h, h], h = sqrt(2A/B)  =>  |phi'(0)| <= sqrt(2AB); sharp-ish
    rng = np.random.default_rng(10)
    for _ in range(200):
        a, w, ph = rng.uniform(0.1, 2), rng.uniform(0.5, 20), rng.uniform(0, 2 * math.pi)
        A, B = a, a * w * w                                    # phi = a sin(w x + ph)
        assert abs(a * w * math.cos(ph)) <= math.sqrt(2 * A * B) + 1e-12
    # Counterexample to "all |sigma_i - 1| <= 2 sqrt(2 L eps)": F(u) = c Q Q^T u has a circle of fixed points
    # (two-depth error eps = 0 on a continuum of targets) yet sigma = 1/(1+c) normal to the circle; kappa = 1 exactly.
    d, c = 8, 0.7
    Q, _ = np.linalg.qr(np.random.default_rng(11).standard_normal((d, 2)))
    for th in (0.0, 1.0, 2.5):
        us = math.sqrt(d) * (Q[:, 0] * math.cos(th) + Q[:, 1] * math.sin(th))
        y = us + c * Q @ (Q.T @ us)
        assert np.allclose(math.sqrt(d) * y / np.linalg.norm(y), us, atol=1e-13)
        n = np.linalg.norm(y)
        A = np.eye(d) + c * Q @ Q.T
        J = math.sqrt(d) / n * (A - np.outer(y / n, (y / n) @ A)) @ (np.eye(d) - np.outer(us, us) / d)
        sv = np.linalg.svd(J, compute_uv=False)
        assert abs(sv[0] - 1) < 1e-13 and abs(sv[1] - 1 / (1 + c)) < 1e-13


def test_f6_rigorous_rounding_floor():
    """Corollary 5: perturbed iteration u_{l+1} = Phi(u_l) moved by geodesic eta' stays within q'^l r + eta'/(1-q') of u*
    when 2 r_- + eta'/(1-q') <= R', q' = m + L(R') R' < 1 (closes F1 GAP 1 for binary32/binary64 state storage)."""
    blk, us = _f6_planted(64, 16, 0.25, 1.0, seed=31)
    wc = _f6_consts(blk)
    tr = _f6_traj(blk, 40, 5)
    m = blk.kappa(tr[29]) * (1 + 1e-12)
    c = _f6_certify(blk, tr[29], tr[30], m, wc)
    assert c is not None
    Rp = 0.5 * (c["r"] + (1 - m) / c["L"])
    qp = m + _f6_L(blk, tr[29], Rp, wc) * Rp
    assert qp < 1
    eta = 0.5 * (1 - qp) * (Rp - 2 * c["r"])
    assert eta > 0
    rng = np.random.default_rng(12)
    u = tr[29].copy()
    d0 = _f6_gdist(u, us)
    for l in range(1, 120):
        v = blk.phi(u)
        t = _f6_tproj(v, rng.standard_normal(blk.d))
        u = _f6_geo(v, t / np.linalg.norm(t), eta * rng.uniform())
        assert _f6_gdist(u, us) <= qp ** l * d0 + eta / (1 - qp) + 1e-12
        assert _f6_gdist(u, tr[29]) <= Rp


# ====================================================================================================
# PART [f6i]  (merged from scratch/coord-3/wave5/build/test_impl_f6.py)
# ====================================================================================================
"""Gate-2 tests for impl/f6_extrapolation_certificate.py against dense binary64 oracles (SVD of DPhi|_T, eigenvalues of
M at the fixed point, long iterations).  Target < 4 s.
Run: pytest -q scratch/coord-3/wave5/build/test_impl_f6.py
"""

import math
import os
import sys

import numpy as np
import pytest


def _impl_dir():
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        if os.path.isfile(os.path.join(d, "impl", "f6_extrapolation_certificate.py")):
            return os.path.join(d, "impl")
        d = os.path.dirname(d)
    raise RuntimeError("impl/ not found")


sys.path.insert(0, _impl_dir())
import f6_extrapolation_certificate as F  # noqa: E402

DIMS = (1024, 2048, 4096, 8192, 16384, 32768)


# ----------------------------------------------------------------------------------------------- dense oracles
def pi(x):
    return math.sqrt(x.size) * x / np.linalg.norm(x)


def G_dense(W1, W2, u, b1=None, b2=None):
    """DPhi(u) P_u = (sqrt d/|y|) P_yhat (I + J) P_u, explicit d x d (binary64)."""
    d = u.size
    u = pi(u)
    t = np.tanh(W1 @ u + (0 if b1 is None else b1))
    y = u + W2 @ t + (0 if b2 is None else b2)
    yh = y / np.linalg.norm(y)
    J = W2 @ ((1 - t * t)[:, None] * W1)
    return math.sqrt(d) / np.linalg.norm(y) * (np.eye(d) - np.outer(yh, yh)) @ (np.eye(d) + J) @ (
        np.eye(d) - np.outer(u, u) / d)


def kappa(W1, W2, u, b1=None, b2=None):
    return np.linalg.norm(G_dense(W1, W2, u, b1, b2), 2)


def geo_pt(u, v, t):
    """Point at geodesic distance t from u (on |u| = sqrt d) in the tangent direction of v."""
    d = u.size
    v = v - u * (u @ v) / d
    v /= np.linalg.norm(v)
    return math.cos(t / math.sqrt(d)) * u + math.sin(t / math.sqrt(d)) * math.sqrt(d) * v


def planted(d, r, c, scale, seed):
    """tanh block with a planted fixed point F(u*) = c u*, |u*| = sqrt d (THM-F1 test helper _f1a_planted)."""
    rng = np.random.default_rng(seed)
    us = pi(rng.normal(size=d))
    W1 = rng.normal(size=(r, d)) / np.sqrt(d)
    W2 = scale * rng.normal(size=(d, r)) / np.sqrt(r)
    h = np.tanh(W1 @ us)
    return us, W1, W2 + np.outer(c * us - W2 @ h, h) / (h @ h)


def M_at(W1, W2, us):
    """Tangent compression M = B^T DPhi(u*) B at a fixed point (Thm A2(b))."""
    d = us.size
    Q, _ = np.linalg.qr(np.column_stack([us, np.eye(d)[:, :d - 1]]))
    B = Q[:, 1:]
    return B.T @ G_dense(W1, W2, us) @ B


def illcond(rng, r, d, kappa_w, scale=1.0):
    U, _ = np.linalg.qr(rng.normal(size=(r, r)))
    V, _ = np.linalg.qr(rng.normal(size=(d, r)))
    return scale * U @ np.diag(np.logspace(0, -math.log10(kappa_w), r)) @ V.T


# ----------------------------------------------------------------------------------------------- m
def test_kappa_bound_is_tight_upper_bound():
    """m >= ||DPhi(u)|_T||_2 (dense SVD), m <= (1 + 1e-7) of it: d in {16 .. 256}, r in {d/4, 5d/8}, biases b1, b2."""
    rng = np.random.default_rng(1)
    worst = 0.0
    for d, r in ((16, 4), (64, 16), (64, 40), (128, 32), (256, 64)):
        for trial in range(3):
            W1 = rng.normal(size=(r, d)) * rng.uniform(0.1, 3) / np.sqrt(d)
            W2 = rng.normal(size=(d, r)) * rng.uniform(0.1, 3) / np.sqrt(r)
            b1 = rng.normal(size=r) if trial >= 1 else None
            b2 = 0.5 * rng.normal(size=d) if trial == 2 else None
            u = rng.normal(size=d)
            m = F.kappa_bound(W1, W2, u, b1, b2)[0]
            k = kappa(W1, W2, u, b1, b2)
            assert k <= m
            worst = max(worst, m / k - 1)
    assert worst < 1e-7


def test_kappa_bound_adversarial_weights():
    """Upper bound under kappa(W1) = 1e8, tied W2 = W1^T (singular Gam), saturated tanh (|a| ~ 1e3, D ~ 0), weights
    of size 1e4, an almost vanishing y (|y| ~ 1e-6 sqrt d), and r > d/2."""
    rng = np.random.default_rng(2)
    d, r = 48, 12
    cases = []
    W1 = illcond(rng, r, d, 1e8, 3.0)
    cases += [(W1, rng.normal(size=(d, r)) / np.sqrt(r)), (W1, W1.T.copy()), (W1, -2 * W1.T)]
    cases += [(rng.normal(size=(r, d)) * 1e3, rng.normal(size=(d, r))), (rng.normal(size=(r, d)) * 1e4 / d,
                                                                           rng.normal(size=(d, r)) * 1e4)]
    W1b, W2b = illcond(rng, 30, d, 1e8), illcond(rng, 30, d, 1e8, 5.0).T
    cases.append((W1b, W2b))
    for W1, W2 in cases:
        for _ in range(3):
            u = rng.normal(size=d)
            m = F.kappa_bound(W1, W2, u)[0]
            assert kappa(W1, W2, u) <= m
    # near-cancellation y = u + W2 tanh(W1 u) ~ 0: W2 chosen so that W2 t ~ -u
    u = pi(rng.normal(size=d))
    W1 = rng.normal(size=(r, d)) / np.sqrt(d)
    t = np.tanh(W1 @ u)
    W2 = -(np.outer(u, t) / (t @ t)) * (1 - 1e-6) + 1e-9 * rng.normal(size=(d, r))
    m = F.kappa_bound(W1, W2, u)[0]
    assert kappa(W1, W2, u) <= m and m > 1e3


# ----------------------------------------------------------------------------------------------- L
def test_lipschitz_bound_dominates_kappa_slopes():
    """|kappa(u) - kappa(v)| <= L(R) dist(u, v) on C_R (dense SVD at both ends) and local finite-difference slopes <=
    L(R): random scales 0.1 .. 30, biases b1, b2, ill-conditioned W1 (1e8), r in {d/4, d/2}, R in 1e-3 .. 1 sqrt d.
    Measured max ratio ~0.2 here; the d = 2 adversary below reaches 0.998."""
    rng = np.random.default_rng(5)
    worst, used = 0.0, 0
    for trial in range(24):
        d = int(rng.choice([8, 16, 32]))
        r = d // 4 if trial % 2 else d // 2
        W1 = rng.normal(size=(r, d)) * 10 ** rng.uniform(-1, 1.5) / np.sqrt(d)
        W2 = rng.normal(size=(d, r)) * 10 ** rng.uniform(-1, 0.7) / np.sqrt(r)
        if trial % 4 == 0:
            W1 = illcond(rng, r, d, 1e8, 10 ** rng.uniform(-1, 1.5))
        b1 = rng.normal(size=r) if trial % 3 == 1 else None
        b2 = 0.3 * rng.normal(size=d) if trial % 3 == 2 else None
        ub = pi(rng.normal(size=d))
        gr = F.weight_grams(W1, W2)
        rc = 10 ** rng.uniform(-3, 0) * math.sqrt(d)
        a, _, y = F.block_forward(W1, W2, ub, b1, b2)
        nb = lambda x: 0.0 if x is None else float(np.linalg.norm(x))  # noqa: E731
        L = F.lipschitz_bound(gr, a, np.linalg.norm(y), rc, d, nb(b1), nb(b2))
        if not math.isfinite(L):
            continue
        used += 1
        k0 = kappa(W1, W2, ub, b1, b2)
        for _ in range(6):
            t = rng.uniform(0.05, 1) * rc
            worst = max(worst, abs(kappa(W1, W2, geo_pt(ub, rng.normal(size=d), t), b1, b2) - k0) / t / L)
            p = geo_pt(ub, rng.normal(size=d), rng.uniform(0, 0.99) * rc)
            hh = 1e-6 * min(1.0, rc)
            worst = max(worst, abs(kappa(W1, W2, geo_pt(p, rng.normal(size=d), hh), b1, b2) - kappa(W1, W2, p, b1, b2))
                        / hh / L)
    assert used >= 15 and worst <= 1.0


def test_lipschitz_bound_sharp_adversary():
    """d = 2, r = 1 instance found by Nelder-Mead on slope / L (scratch search): W1 row of norm 3543 with a at the
    tanh'' peak, tiny W2.  The central-difference slope reaches 0.998 L; the J' term alone is attained to 1e-5."""
    W1 = np.array([[-2733.94352491, -2253.71673102]])
    W2 = np.array([[-0.00029402], [-0.00024256]])
    ub, v = pi(np.array([0.89941349, -1.09135483])), None
    gr = F.weight_grams(W1, W2)
    a, _, y = F.block_forward(W1, W2, ub)
    best = 0.0
    for th in np.linspace(0, math.pi, 7):
        v = np.array([math.cos(th), math.sin(th)])
        hh = 1e-7
        sl = abs(kappa(W1, W2, geo_pt(ub, v, hh)) - kappa(W1, W2, geo_pt(ub, v, -hh))) / (2 * hh)
        best = max(best, sl / F.lipschitz_bound(gr, a, np.linalg.norm(y), hh, 2))
    assert 0.99 < best <= 1.0


# ----------------------------------------------------------------------------------------------- certificate
def _iterate(W1, W2, u, k):
    for _ in range(k):
        u = F.postnorm_step(W1, W2, u)
    return u


def test_certificate_sound_and_nonvacuous_on_contracting_block():
    """Planted contracting block (d = 64, r = 16, c = 1.5): not certified at P = 2 / 6 (h = 67 / 3.3), certified at
    P = 8 (h = 0.93), P = 10 (h = 0.25, q = 0.783) and P = 30 (q = 0.7486 = m); every claim checked against the
    iteration: dist(Phi^k ubar, u*) <= q^k r_-, and ||M^k||_2 <= q^k, rho(M) <= q at u* (dense)."""
    us, W1, W2 = planted(64, 16, 1.5, 0.5, 3)
    rng = np.random.default_rng(0)
    gr = F.weight_grams(W1, W2)
    ustar = _iterate(W1, W2, pi(us + 0.3 * rng.normal(size=64)), 400)
    M = M_at(W1, W2, ustar)
    n_cert = 0
    for P in (2, 6, 8, 10, 30):
        ub = _iterate(W1, W2, pi(us + 0.3 * np.random.default_rng(0).normal(size=64)), P)
        out = F.certify_postnorm(W1, W2, ub, grams=gr)
        if not out["certified"]:
            continue
        n_cert += 1
        q, rm = out["q"], out["r_minus"]
        assert 0 < out["h"] < 1 and q < 1 and out["m"] < 1
        assert F.geodesic(ub, ustar) <= rm * (1 + 1e-9) + 1e-12
        u = ub
        for k in range(1, 40):
            u = F.postnorm_step(W1, W2, u)
            assert F.geodesic(u, ustar) <= q ** k * rm * (1 + 1e-9) + 1e-12
        Mk = np.eye(M.shape[0])
        for k in range(1, 6):
            Mk = Mk @ M
            assert np.linalg.norm(Mk, 2) <= q ** k * (1 + 1e-9)
        assert np.abs(np.linalg.eigvals(M)).max() <= q
    assert n_cert == 3


def test_never_certifies_diverging_or_unstable_instances():
    """Unstable planted fixed points (rho(M) > 1) started at u* + noise, and a sweep of random blocks: every certified
    instance is checked by 300 further steps (distance to the claimed u* bound), none of the unstable ones certifies."""
    rng = np.random.default_rng(7)
    for seed, (c, scale) in enumerate(((0.1, 1.6), (0.05, 2.5), (-0.3, 1.0), (0.8, 3.0))):
        us, W1, W2 = planted(32, 8, c, scale, seed)
        if np.abs(np.linalg.eigvals(M_at(W1, W2, us))).max() <= 1:
            continue
        u = pi(us + 1e-3 * rng.normal(size=32))
        for k in range(30):
            assert not F.certify_postnorm(W1, W2, u)["certified"]
            u = F.postnorm_step(W1, W2, u)
    hits = 0
    for trial in range(40):
        d, r = 24, 6
        us, W1, W2 = planted(d, r, rng.uniform(-0.5, 2.5), rng.uniform(0.2, 2.5), 100 + trial)
        u = _iterate(W1, W2, pi(rng.normal(size=d)), int(rng.integers(3, 40)))
        out = F.certify_postnorm(W1, W2, u)
        if out["certified"]:
            hits += 1
            v = u
            for k in range(1, 300):
                v = F.postnorm_step(W1, W2, v)
            assert F.geodesic(u, v) <= out["r_minus"] * (1 + 1e-9) + 1e-12
            assert F.geodesic(F.postnorm_step(W1, W2, v), v) <= 2 * out["q"] ** 299 * out["r_minus"] + 1e-9
    assert hits >= 3


def test_geodesic_accuracy():
    rng = np.random.default_rng(3)
    for d in (2, 64, 4096):
        u = pi(rng.normal(size=d))
        for th in (1e-12, 1e-6, 0.3, 1.5, math.pi - 1e-6):
            v = geo_pt(u, rng.normal(size=d), th * math.sqrt(d))
            s = F.geodesic(u, 7.0 * v)
            assert th * math.sqrt(d) <= s * (1 + 1e-12) and s <= th * math.sqrt(d) * (1 + 1e-9) + 1e-14


# ----------------------------------------------------------------------------------------------- Lanczos tier, p-step
def planted_b(d, r, g=0.5, c=1.0, alpha=1.0, beta=0.0, seed=0, bscale=0.3):
    """PART_F6 planted families (explore_lip.planted): biases b1, b2 with F(u*) = c u*."""
    rng = np.random.default_rng(seed)
    W1 = alpha * rng.standard_normal((r, d)) / math.sqrt(d)
    b1 = bscale * rng.standard_normal(r)
    W2 = g * rng.standard_normal((d, r)) / math.sqrt(r) - beta * W1.T
    us = pi(rng.standard_normal(d))
    return W1, b1, W2, c * us - W2 @ np.tanh(W1 @ us + b1), us


def test_lanczos_factor_pins_and_coverage():
    """sqrt(F) = min(B5, KW) against PART_F6 Table D (KW column where it wins); coverage at delta = 0.05 on a spectrum
    built to defeat short Krylov spaces (the raw Ritz value fails > 50 % of the time, xi F fails <= delta)."""
    for k, n, dl, want in ((32, 1023, 1e-9, 1.0869), (64, 1023, 1e-9, 1.0194), (32, 32767, 1e-9, 1.1016),
                           (16, 1023, 1e-3, 1.0678), (128, 1023, 1e-9, 1.0065)):
        assert abs(math.sqrt(F.lanczos_factor(k, n, dl)) - want) < 2e-3
    n, k, delta = 200, 4, 0.05
    lam = np.r_[1.0, np.linspace(0.0, 0.9, n - 1)]
    Fk = F.lanczos_factor(k, n, delta)
    rng = np.random.default_rng(9)
    xs = [F.ritz_top(lambda v: lam * v, rng.standard_normal(n), k) for _ in range(300)]
    assert np.mean([x * Fk < 1.0 for x in xs]) <= delta and np.mean([x < 0.99 for x in xs]) > 0.5


def test_lanczos_tier_brackets_kappa():
    """tier "lanczos": m_low <= kappa <= m (12 probes x 3 blocks with biases) and m <= kappa sqrt(F) (1 + 1e-9)."""
    for seed, (d, g, c) in enumerate(((48, 0.5, 1.0), (96, 0.25, 1.0), (64, 1.5, 0.3))):
        W1, b1, W2, b2, us = planted_b(d, d // 4, g, c, seed=20 + seed)
        sq = math.sqrt(F.lanczos_factor(12, d - 1, 1e-6))
        for pr in range(12):
            u = pi(us + 0.5 * np.random.default_rng(pr).standard_normal(d))
            k = kappa(W1, W2, u, b1, b2)
            m, lo, dl = F.kappa_upper(W1, W2, u, b1, b2, tier="lanczos", k=12, delta=1e-6, seed=pr)[:3]
            assert lo <= k * (1 + 1e-12) and k <= m <= k * sq * (1 + 1e-9) and dl == 1e-6


def test_auto_tier_switch_and_rerun(monkeypatch):
    """tier "auto": exact (delta 0) for d <= D_EXACT; above it Lanczos k = 32, rerun at k = 64 when m_low > 0.9
    (delta_total = 2 delta); certificates agree with the exact tier on the planted family A / B block."""
    W1, b1, W2, b2, us = planted_b(64, 16, 0.25, 1.0, seed=3)
    tr = [pi(us + 0.3 * np.random.default_rng(1).standard_normal(64))]
    for _ in range(30):
        tr.append(F.postnorm_step(W1, W2, tr[-1], b1, b2))
    ex = F.certify_postnorm(W1, W2, tr[20], b1, b2)
    assert ex["certified"] and ex["delta_total"] == 0.0
    monkeypatch.setattr(F, "D_EXACT", 32)
    lz = F.certify_postnorm(W1, W2, tr[20], b1, b2)
    assert lz["certified"] and lz["delta_total"] == F.DELTA and ex["m"] <= lz["m"] <= ex["m"] * 1.11
    W1, b1, W2, b2, us = planted_b(64, 16, 0.5, 1.0, seed=9)          # family B: kappa(u*) = 0.976 -> m_low > 0.9
    m, lo, dl = F.kappa_upper(W1, W2, us, b1, b2)[:3]
    assert dl == 2 * F.DELTA and lo > 0.9 and lo <= kappa(W1, W2, us, b1, b2) <= m


def test_pstep_certifies_nonnormal_block_and_claims_hold():
    """Family D (d = 128, ||M|| = 1.149 > 1 > rho = 0.708): one-step never certifies; p = 4 certifies at P = 32 and 40.
    Checked: dist(Phi^{4a} ubar, u*) <= q_p^a r_-, ||M^4|| <= q_p, rho(M) <= q_p^(1/4), ||M|| <= normM_ub,
    sup_k ||M^k|| <= supk_ub (k <= 24), dist(ubar, u*) <= r_-."""
    d = 128
    W1, b1, W2, b2, us = planted_b(d, d // 4, 0.5, 0.5, 1.0, 0.5, seed=1000 + d)
    M = M_at_b = G_dense(W1, W2, us, b1, b2)
    rho, nM = np.abs(np.linalg.eigvals(M_at_b)).max(), np.linalg.norm(M, 2)
    assert nM > 1 > rho
    tr = [pi(np.random.default_rng(7).standard_normal(d))]
    for _ in range(90):
        tr.append(F.postnorm_step(W1, W2, tr[-1], b1, b2))
    gr = F.weight_grams(W1, W2)
    hits = 0
    for P in (16, 32, 40):
        assert not F.certify_postnorm(W1, W2, tr[P - 1], b1, b2, gr)["certified"]
        o = F.certify_pstep(W1, W2, tr[P - 4], 4, b1, b2, gr)
        if not o["certified"]:
            continue
        hits += 1
        assert F.geodesic(tr[P - 4], us) <= o["r_minus"] and o["q_p"] < 1 and o["delta_total"] == F.DELTA
        for a in range(1, 12):
            assert F.geodesic(tr[P - 4 + 4 * a], us) <= o["q_p"] ** a * o["r_minus"] * (1 + 1e-9) + 1e-12
        assert np.linalg.norm(np.linalg.matrix_power(M, 4), 2) <= o["q_p"] and rho <= o["rho_ub"]
        assert nM <= o["normM_ub"]
        assert max(np.linalg.norm(np.linalg.matrix_power(M, k), 2) for k in range(1, 25)) <= o["supk_ub"]
    assert hits == 2


def test_prenorm_lipschitz_bound():
    """PART_F6 Thm 1': ||DG(x) - DG(x')|| <= L_pre |x - x'| for G(x) = x + f(Pi x) on segments with |x| >= rho_lo sqrt d
    (dense Jacobians; adversarial kappa(W1) = 1e8 and large weights; rho_lo in {0.5, 1, 2})."""
    rng = np.random.default_rng(12)
    d, r = 24, 6

    def DG(W1, W2, x, b1):
        n = np.linalg.norm(x)
        u, xh = math.sqrt(d) * x / n, x / n
        t = np.tanh(W1 @ u + b1)
        return np.eye(d) + W2 @ ((1 - t * t)[:, None] * W1) @ (math.sqrt(d) / n * (np.eye(d) - np.outer(xh, xh)))

    worst = 0.0
    for trial in range(12):
        W1 = illcond(rng, r, d, 1e8, 3.0) if trial % 3 == 0 else rng.normal(size=(r, d)) * 10 ** rng.uniform(-1, 1)
        W2, b1 = rng.normal(size=(d, r)) * 10 ** rng.uniform(-1, 1), rng.normal(size=r)
        gr = F.weight_grams(W1, W2)
        for rho_lo in (0.5, 1.0, 2.0):
            Lp = F.lipschitz_prenorm(gr, rho_lo, d)
            for _ in range(5):
                x = rng.normal(size=d)
                x *= rho_lo * math.sqrt(d) * rng.uniform(1.0, 1.5) / np.linalg.norm(x)
                x2 = x + rng.normal(size=d) * 1e-3 * rho_lo
                if np.linalg.norm(x2) < rho_lo * math.sqrt(d):
                    continue
                worst = max(worst, np.linalg.norm(DG(W1, W2, x, b1) - DG(W1, W2, x2, b1), 2)
                            / np.linalg.norm(x - x2) / Lp)
    assert 0 < worst <= 1.0


# ----------------------------------------------------------------------------------------------- cost, regression
def test_cost_table_and_production_run():
    """flops(d, r = d/4) at d = 1024 .. 32768: the exact tier grows like r^3 (469 forward steps at d = 1024, 15010 at
    32768), the Lanczos tier stays at ~64 forward steps at every d (PART_F6 Table E); offline tool, not on the forward
    path: zero regression at N = 1024 by construction.  One real run at d = 1024, r = 256: exact m matches a
    300-step power-iteration lower bound to 1e-6, the Lanczos tier brackets it."""
    rows = [F.flops(d, d // 4) for d in DIMS]
    for a, b in zip(rows, rows[1:]):
        assert 7.9 < b["exact"] / a["exact"] < 8.1 and 7.9 < b["grams"] / a["grams"] < 8.1
    assert 460 < rows[0]["exact"] / rows[0]["fwd"] < 480 and rows[-1]["bytes_exact"] < 7e9
    assert all(60 < x["lanczos"] / x["fwd"] < 80 for x in rows)
    d, r = 1024, 256
    rng = np.random.default_rng(9)
    W1 = rng.normal(size=(r, d)) / np.sqrt(d)
    W2 = 0.5 * rng.normal(size=(d, r)) / np.sqrt(r)
    u = pi(rng.normal(size=d))
    gr = F.weight_grams(W1, W2)
    m = F.kappa_bound(W1, W2, u, grams=gr)[0]
    K, Kt = F.tangent_ops(W1, W2, u)
    v = rng.normal(size=d)
    for _ in range(300):
        v = Kt(K(v))
        v /= np.linalg.norm(v)
    lo = np.linalg.norm(K(v))
    assert lo <= m <= lo * (1 + 1e-6)
    ml, mlo = F.kappa_upper(W1, W2, u, grams=gr, tier="lanczos")[:2]
    assert mlo <= m * (1 + 1e-12) and m <= ml <= m * 1.11
    W1c = W1.copy()
    assert F.certify_postnorm(W1, W2, u, grams=gr)["m"] == F.certify_postnorm(W1, W2, u)["m"]
    assert np.array_equal(W1, W1c)
