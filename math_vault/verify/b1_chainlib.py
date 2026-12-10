"""
b1_chainlib.py -- numerical core for theorem B1 (noise-robust minimax chains of odd
polynomials for the polar factor).  Dependencies: numpy + mpmath (+ stdlib fractions).

Notation (matches the theorem doc)
----------------------------------
  d = 2q+1 in {3,5,7};  p(x) = c1 x + c3 x^3 + ... + cd x^d,  coeffs = [c1, c3, ..., cd]
  E_d(rho)  = min_p max_{[rho,1]} |p(x) - 1|          (odd p, degree <= d)
  R_d(rho)  = (1 - E_d) / (1 + E_d)                    (best min/max ratio of the image)
  Weyl interval model: spectrum in [l,u], stage computes p(X)+E, ||E||_2 <= eta*b,
      b = max_[l,u] p, a = min_[l,u] p   ==>  new spectrum in [a - eta b, (1+eta) b].
  Greedy recursion:  rho_{t+1} = (R_d(rho_t) - eta) / (1 + eta),
                     eps_T     = (1 - rho_T) / (1 + rho_T).

Main entry points
-----------------
  remez_odd(rho, d, dps)            mpmath Remez (>= 40 digits), returns coeffs, E, alternation
                                    points and an mp bracket [E_lo, E_hi]
  remez_odd_f64(rho, d)             fast float64 path
  E_d(rho, d), R_d(rho, d)          values (mp)
  E_bounds_bernstein(rho, d)        PROVEN closed-form two-sided bound on E_d
  poly_range_exact(c, lo, hi)       exact-rational enclosure of min/max of p on [lo,hi]
  certify_bracket(c, lo, hi)        exact-rational certified bracket of E_d(lo/hi) plus exact
                                    sup|p-1|; no floating point, no grid sampling
  greedy_recursion(rho0, d, T, eta) the scalar recursion (rho_t, E_t, eps_t)
  greedy_chain(rho0, d, T, eta)     the mp chain with coefficients in a chosen gauge
  to_gauge(...)                     gauge conversion ('symmetric' <-> 'upper')
  noise_floor / rho_unstable / rho_min_cert      fixed points and horizons
  build_f64_chain(...)              float64 chain with exact-rational certified intervals
  certify_stored_chain(chain)       re-certify a chain loaded from chains.json
  load_chains(path)                 loader for benchmarks/b1_minimax/chains.json
"""
from __future__ import annotations

import json
import math
import os
from fractions import Fraction

import mpmath as mp
import numpy as np

DEFAULT_DPS = 50
ASYMPTOTIC_DELTA = mp.mpf(10) ** (-30)   # below this 1-rho, use the proven Bernstein enclosure
_HERE = os.path.dirname(os.path.abspath(__file__))
CHAINS_JSON = os.path.normpath(os.path.join(_HERE, "..", "benchmarks", "b1_minimax", "chains.json"))


# ----------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------
def _q_of(d: int) -> int:
    if d not in (1, 3, 5, 7, 9, 11):
        raise ValueError("d must be odd and small")
    return (d - 1) // 2


def to_frac(x) -> Fraction:
    """Exact conversion float / mpf / int / Fraction / decimal-string -> Fraction."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x))
    if isinstance(x, (float, np.floating)):
        return Fraction(float(x))
    if isinstance(x, mp.mpf):
        sign, man, exp, _bc = x._mpf_
        v = Fraction(int(man)) * (Fraction(2) ** int(exp))
        return -v if sign else v
    if isinstance(x, str):
        if x.strip().lower().startswith(("0x", "-0x", "+0x")):
            return Fraction(float.fromhex(x))
        return Fraction(x)
    raise TypeError(f"cannot convert {type(x)} exactly")


def frac_to_mpf(fr: Fraction, dps: int = DEFAULT_DPS):
    with mp.workdps(dps):
        return mp.mpf(fr.numerator) / mp.mpf(fr.denominator)


def frac_to_float_down(fr: Fraction) -> float:
    """Largest-or-safe float64 <= fr (outward rounding, rigorous)."""
    f = float(fr)
    while Fraction(f) > fr:
        f = math.nextafter(f, -math.inf)
    return f


def frac_to_float_up(fr: Fraction) -> float:
    f = float(fr)
    while Fraction(f) < fr:
        f = math.nextafter(f, math.inf)
    return f


def peval(c, x):
    """Odd polynomial sum_k c[k] x^(2k+1) for any numeric type (Horner in y = x^2)."""
    y = x * x
    acc = c[-1]
    for ck in reversed(c[:-1]):
        acc = acc * y + ck
    return acc * x


def pderiv_y(c):
    """Coefficients (ascending in y = x^2) of p'(x) = sum_k (2k+1) c[k] y^k."""
    return [(2 * k + 1) * ck for k, ck in enumerate(c)]


def _horner(g, y):
    acc = g[-1]
    for gk in reversed(g[:-1]):
        acc = acc * y + gk
    return acc


def newton_schulz_coeffs(d: int):
    """Limit rho -> 1 of the minimax polynomial: x * sum_{k<=q} a_k (1-x^2)^k,
    a_k = (2k-1)!!/(2^k k!) (Taylor of (1-z)^(-1/2)).  Returned as exact Fractions [c1,c3,..]."""
    q = _q_of(d)
    a = [Fraction(1)]
    for k in range(1, q + 1):
        a.append(a[-1] * Fraction(2 * k - 1, 2 * k))
    c = [Fraction(0)] * (q + 1)
    for k in range(q + 1):
        for j in range(k + 1):
            c[j] += a[k] * math.comb(k, j) * (-1) ** j
    return c


def C_d(d: int) -> Fraction:
    """E_d(rho) ~ C_d (1-rho)^(q+1) as rho -> 1;  C_d = (2q+1)!! / (2^(2q+1) (q+1)!)."""
    q = _q_of(d)
    dfact = 1
    for k in range(1, 2 * q + 2, 2):
        dfact *= k
    return Fraction(dfact, 2 ** (2 * q + 1) * math.factorial(q + 1))


def E_bounds_bernstein(rho, d: int, dps: int = DEFAULT_DPS, delta=None):
    """PROVEN two-sided bound (Bernstein mean-value theorem applied to (1-z)^(-1/2), z = 1-x^2):
         rho * K * Z^(q+1)  <=  E_d(rho)  <=  K * Z^(q+1) * rho^-(2q+3),
       Z = 1 - rho^2,  K = (2q+1)!! / (2^(3q+2) (q+1)!) = C_d / 2^(q+1).
       Returns (lo, hi) as mpf.  `delta` = 1 - rho may be given instead of rho (tiny delta)."""
    q = _q_of(d)
    n = 2 * q + 3
    with mp.workdps(dps + 10):
        slack = mp.mpf(10) ** (-dps)          # absorbs the (few-ulp) mp rounding of this routine
        K = mp.mpf(C_d(d).numerator) / C_d(d).denominator / mp.mpf(2) ** (q + 1)
        if delta is not None and mp.mpf(delta) < mp.mpf("1e-3"):
            # tiny delta: never form rho = 1 - delta (its exponent may be astronomically small);
            # use  1 - delta <= rho  and  rho^-n <= 1/(1 - n delta) <= 1 + 2 n delta  (n delta <= 1/2)
            delta = mp.mpf(delta)
            core = K * (delta * (2 - delta)) ** (q + 1)
            return core * (1 - delta) * (1 - slack), core * (1 + 2 * n * delta) * (1 + slack)
        rho_ = (1 - mp.mpf(delta)) if delta is not None else mp.mpf(rho)
        Z = (1 - rho_) * (1 + rho_)
        core = K * Z ** (q + 1)
        return core * rho_ * (1 - slack), core / rho_ ** n * (1 + slack)


# ----------------------------------------------------------------------------------------
# Remez exchange (mpmath)
# ----------------------------------------------------------------------------------------
def _shifted_deriv(c, A, W):
    """h(s) = p'(x) with y = x^2 = A + W s  (ascending coefficients in s)."""
    g = pderiv_y(c)
    n = len(g)
    h = list(g)
    # Taylor shift by A (repeated synthetic division)
    for i in range(n - 1):
        for j in range(n - 2, i - 1, -1):
            h[j] = h[j] + A * h[j + 1]
    wk = 1
    for k in range(n):
        h[k] = h[k] * wk
        wk = wk * W
    return h


def _real_roots_unit_mp(h):
    """Real roots of sum h[k] s^k in the open interval (0,1) (mp), assuming they are simple.
    Recursive: the roots of h' in (0,1) split (0,1) into monotone pieces; each piece with a sign
    change holds exactly one root, found by safeguarded Newton.  Returns a sorted list."""
    h = list(h)
    while len(h) > 1 and h[-1] == 0:
        h.pop()
    n = len(h) - 1
    if n <= 0:
        return []
    if n == 1:
        s = -h[0] / h[1]
        return [s] if 0 < s < 1 else []
    dh = [k * h[k] for k in range(1, n + 1)]
    knots = [mp.mpf(0)] + _real_roots_unit_mp(dh) + [mp.mpf(1)]
    vals = [_horner(h, t) for t in knots]
    tol = mp.mpf(2) ** (-(mp.mp.prec - 6))
    out = []
    for i in range(len(knots) - 1):
        a, b, fa, fb = knots[i], knots[i + 1], vals[i], vals[i + 1]
        if fa == 0 or fb == 0 or (fa > 0) == (fb > 0):
            continue
        x = (a + b) / 2
        for _ in range(4 * mp.mp.prec):
            fx = _horner(h, x)
            if fx == 0:
                break
            if (fx > 0) == (fa > 0):
                a = x
            else:
                b = x
            dfx = _horner(dh, x)
            xn = x - fx / dfx if dfx != 0 else (a + b) / 2
            if not (a < xn < b):
                xn = (a + b) / 2
            if abs(xn - x) <= tol * abs(xn):
                x = xn
                break
            x = xn
        out.append(x)
    return out


def _solve_reference(xs, q):
    """Levelled reference solve: sum_k c_k x_j^(2k+1) + (-1)^j E = 1 (so p(x_0)-1 = -E)."""
    n = q + 2
    M = mp.matrix(n, n)
    for j, x in enumerate(xs):
        y = x * x
        v = x
        for k in range(q + 1):
            M[j, k] = v
            v = v * y
        M[j, q + 1] = (-1) ** j
    sol = mp.lu_solve(M, mp.matrix([1] * n))
    return [sol[k] for k in range(q + 1)], sol[q + 1]


def remez_odd(rho=None, d: int = 5, dps: int = DEFAULT_DPS, x_init=None, delta=None, maxit: int = 100):
    """Best uniform approximation of 1 on [rho,1] by odd polynomials of degree <= d (Remez, mpmath).

    Parameters: rho in (0,1) (float / mpf / Fraction / str) or delta = 1 - rho (for rho very close to 1).
    Returns dict:
      d, q, rho (mpf), delta (mpf), coeffs [c1, c3, ..] (mpf), E (levelled error, mpf),
      alt  : the q+2 alternation points rho = x_0 < x_1 < .. < x_q < x_{q+1} = 1,
      errs : p(x_j) - 1  (alternate in sign, starting with -E at x_0),
      E_lo : min_j |p(x_j) - 1|   (de la Vallee-Poussin lower bound for E_d(rho)),
      E_hi : max over {rho, 1, positive roots of p'} of |p - 1|  (= sup_[rho,1] |p-1|, no sampling),
      R    : (1-E)/(1+E),  iters, dps.
    The bracket here is evaluated in `dps`-digit mp arithmetic; use certify_bracket() for the
    exact-rational version of the same statement.
    """
    q = _q_of(d)
    if q == 0:
        with mp.workdps(dps + 10):
            r = mp.mpf(rho) if delta is None else 1 - mp.mpf(delta)
            E = (1 - r) / (1 + r)
            return dict(d=1, q=0, rho=r, delta=1 - r, coeffs=[2 / (1 + r)], E=E, alt=[r, mp.mpf(1)],
                        errs=[-E, E], E_lo=E, E_hi=E, R=r, iters=0, dps=dps)
    with mp.workdps(dps + 15):
        if delta is not None:
            dl = mp.mpf(delta)
        else:
            if isinstance(rho, Fraction):
                rho = mp.mpf(rho.numerator) / rho.denominator
            dl = 1 - mp.mpf(rho)
        if not (0 < dl < 1):
            raise ValueError("need 0 < rho < 1")
        lg_d = max(0, int(mp.ceil(-mp.log10(dl))))
    extra_hi = (q + 3) * lg_d
    with mp.workdps(dps + 15 + lg_d):
        r_tmp = mp.mpf(rho) if delta is None else 1 - mp.mpf(delta)
        lg_r = max(0, int(mp.ceil(-mp.log10(r_tmp))))
    work = dps + 20 + extra_hi + 2 * lg_r
    with mp.workdps(work):
        if delta is not None:
            dl = mp.mpf(delta)
            r = 1 - dl
        else:
            r = mp.mpf(rho) if not isinstance(rho, Fraction) else mp.mpf(rho.numerator) / rho.denominator
            dl = 1 - r
        one = mp.mpf(1)
        A = r * r
        W = dl * (1 + r)            # 1 - rho^2
        if x_init is not None:
            interior = [mp.mpf(x) for x in x_init]
        else:
            # Chebyshev extrema in the variable y = x^2 work for all rho (they are the exact
            # answer as rho -> 1 and remain inside the basin of attraction as rho -> 0).
            interior = [mp.sqrt(A + W * (1 - mp.cos(mp.pi * j / (q + 1))) / 2) for j in range(1, q + 1)]
        tol = mp.mpf(10) ** (-(work - 8))
        c = None
        E = None
        it = 0
        ok = False
        prev_step = None
        for it in range(1, maxit + 1):
            xs = [r] + interior + [one]
            c, E = _solve_reference(xs, q)
            h = _shifted_deriv(c, A, W)
            s_roots = _real_roots_unit_mp(h)
            if len(s_roots) != q:
                break
            new = [mp.sqrt(A + W * s) for s in s_roots]
            step = max(abs(a - b) for a, b in zip(new, interior)) / dl
            interior = new
            if step <= tol or (prev_step is not None and step >= prev_step and step < mp.mpf(10) ** (-(work // 2))):
                ok = True
                break
            prev_step = step
        if not ok:
            if x_init is not None:
                # retry from the default start
                return remez_odd(rho=rho, d=d, dps=dps, delta=delta, maxit=maxit)
            # continuation from a milder interval (closer to 1)
            r_mid = mp.sqrt(r) if r < mp.mpf("0.5") else (1 + r) / 2
            prev = remez_odd(rho=r_mid, d=d, dps=dps, maxit=maxit)
            # map the interior points affinely in y
            A2 = prev["rho"] ** 2
            W2 = 1 - A2
            guess = [mp.sqrt(A + W * ((x * x - A2) / W2)) for x in prev["alt"][1:-1]]
            return remez_odd(rho=rho, d=d, dps=dps, delta=delta, x_init=guess, maxit=maxit)
        # final levelled solve on the converged reference and bracket
        xs = [r] + interior + [one]
        c, E = _solve_reference(xs, q)
        h = _shifted_deriv(c, A, W)
        s_roots = _real_roots_unit_mp(h)
        crit = [mp.sqrt(A + W * s) for s in s_roots]
        pts = [r] + crit + [one]
        errs = [peval(c, x) - 1 for x in pts]
        alternates = all(errs[j] * errs[j + 1] < 0 for j in range(len(errs) - 1)) and len(pts) == q + 2
        E_lo = min(abs(e) for e in errs) if alternates else mp.mpf(0)
        E_hi = max(abs(e) for e in errs)
        out = dict(d=d, q=q, rho=r, delta=dl, coeffs=c, E=E, alt=pts, errs=errs, E_lo=E_lo, E_hi=E_hi,
                   R=(1 - E) / (1 + E), iters=it, dps=dps, work_dps=work, alternates=alternates)
    return out


# ----------------------------------------------------------------------------------------
# closed form for d = 3
# ----------------------------------------------------------------------------------------
def cubic_closed_form(rho, dps: int = DEFAULT_DPS):
    """Optimal cubic on [rho,1]:  p(x) = beta (s x - x^3),  s = 1 + rho + rho^2,
       M = 2 s^(3/2) / (3 sqrt 3) (max, at x1 = sqrt(s/3)),  m = rho (1 + rho) (min, at rho and 1),
       beta = 2/(M+m),  E_3 = (M-m)/(M+m),  R_3 = m/M = 3 sqrt3 rho (1+rho) / (2 s^(3/2))."""
    with mp.workdps(dps + 10):
        r = mp.mpf(rho) if not isinstance(rho, Fraction) else mp.mpf(rho.numerator) / rho.denominator
        s = 1 + r + r * r
        M = 2 * s ** mp.mpf(1.5) / (3 * mp.sqrt(3))
        m = r * (1 + r)
        beta = 2 / (M + m)
        return dict(coeffs=[beta * s, -beta], E=(M - m) / (M + m), R=m / M, x1=mp.sqrt(s / 3), beta=beta)


# ----------------------------------------------------------------------------------------
# fast float64 Remez
# ----------------------------------------------------------------------------------------
def remez_odd_f64(rho: float, d: int = 5, maxit: int = 40):
    """Fast float64 Remez in the basis x * w^k, w = (1 - x^2)/(1 - rho^2) (well conditioned for
    all rho).  Returns (coeffs [c1,c3,..] np.ndarray, E, alternation points).

    Accuracy: the returned polynomial is optimal to a few 1e-16 in sup-norm (checked against the
    exact certifier).  E is returned as (b-a)/(b+a) from the polynomial's own extrema, so it is
    relatively accurate while 1-E or E are well above 1e-16; E carries ~1e-16 *absolute* error.
    For rho > 0.9 the monomial conversion is ill-conditioned, so the mp path (30 digits) is used."""
    q = _q_of(d)
    rho = float(rho)
    if q == 0:
        return np.array([2.0 / (1.0 + rho)]), (1 - rho) / (1 + rho), np.array([rho, 1.0])
    if rho > 0.9:
        res = remez_odd(rho, d, dps=30)
        return (np.array([float(v) for v in res["coeffs"]]), float(res["E"]),
                np.array([float(v) for v in res["alt"]]))
    r2 = rho * rho
    Z = (1.0 - rho) * (1.0 + rho)
    j = np.arange(1, q + 1)
    v_int = (1.0 - np.cos(np.pi * j / (q + 1))) / 2.0        # v = (x^2 - rho^2)/Z, increasing in x
    a = None
    prev = np.inf
    ksign = (-1.0) ** np.arange(q + 2)
    for _ in range(maxit):
        v = np.concatenate(([0.0], v_int, [1.0]))
        w = 1.0 - v
        x = np.sqrt(r2 + Z * v)
        M = np.empty((q + 2, q + 2))
        for k in range(q + 1):
            M[:, k] = x * w ** k
        M[:, q + 1] = ksign
        # row scaling (the first row is O(rho))
        sc = 1.0 / np.max(np.abs(M), axis=1)
        sol = np.linalg.solve(M * sc[:, None], sc)
        a = sol[: q + 1]
        # p'(x) * Z = Z G(w) - 2 (1 - Z w) G'(w),  G(w) = sum a_k w^k
        G = np.polynomial.Polynomial(a)
        crit = Z * G - 2.0 * np.polynomial.Polynomial([1.0, -Z]) * G.deriv()
        rts = crit.roots()
        rts = rts[np.abs(rts.imag) < 1e-9 * (1 + np.abs(rts))].real
        vr = np.sort(1.0 - rts[(rts > 0) & (rts < 1)])
        if len(vr) != q:
            res = remez_odd(rho, d, dps=30)
            return (np.array([float(t) for t in res["coeffs"]]), float(res["E"]),
                    np.array([float(t) for t in res["alt"]]))
        step = float(np.max(np.abs(vr - v_int)))
        v_int = vr
        if step < 1e-14 or (step < 1e-9 and step >= prev):
            break
        prev = step
    # monomial coefficients: x * sum_k a_k ((1 - y)/Z)^k
    c = np.zeros(q + 1)
    for k in range(q + 1):
        for i in range(k + 1):
            c[i] += a[k] / Z ** k * math.comb(k, i) * (-1.0) ** i
    alt = np.sqrt(r2 + Z * np.concatenate(([0.0], v_int, [1.0])))
    pv = peval(list(c), alt)
    lo_v, hi_v = float(np.min(pv)), float(np.max(pv))
    c = c * (2.0 / (lo_v + hi_v))
    return c, (hi_v - lo_v) / (hi_v + lo_v), alt


# ----------------------------------------------------------------------------------------
# E_d, R_d and the scalar recursion
# ----------------------------------------------------------------------------------------
def E_d(rho=None, d: int = 5, dps: int = DEFAULT_DPS, delta=None):
    """E_d(rho) as mpf.  For 1 - rho < 1e-30 the proven Bernstein enclosure is used (its two ends
    agree to a relative (2q+4)(1-rho), i.e. to > 28 digits) and the upper end is returned."""
    with mp.workdps(dps + 10):
        dl = mp.mpf(delta) if delta is not None else None
        if dl is None:
            rr = mp.mpf(rho) if not isinstance(rho, Fraction) else mp.mpf(rho.numerator) / rho.denominator
            if rr >= 1:
                return mp.mpf(0)
            dl_chk = 1 - rr
        else:
            dl_chk = dl
        if dl_chk < ASYMPTOTIC_DELTA:
            return E_bounds_bernstein(rho, d, dps=dps, delta=dl)[1]
    return remez_odd(rho=rho, d=d, dps=dps, delta=delta)["E"]


def R_d(rho, d: int = 5, dps: int = DEFAULT_DPS):
    E = E_d(rho, d, dps)
    with mp.workdps(dps + 10):
        return (1 - E) / (1 + E)


def greedy_recursion(rho0, d: int, T: int, eta=0, dps: int = DEFAULT_DPS):
    """Scalar greedy recursion in the Weyl interval model.

    `eta` may be a scalar or a per-stage list [eta_0, .., eta_{T-1}] (mixed-precision schedules; the
    recursion and the optimality proof are unchanged).
    Tracks delta_t = 1 - rho_t (so that the noise-free chain can be followed far below 1e-16):
        delta_{t+1} = (2 E_t/(1+E_t) + 2 eta) / (1 + eta),    eps_t = delta_t / (2 - delta_t).
    Returns dict(rho=[..], delta=[..], E=[E_0..E_{T-1}], eps=[eps_0..eps_T], collapsed_at=None|t)
    `collapsed_at = t` means the certified lower endpoint after stage t is <= 0 (no certificate);
    eps entries from there on are None."""
    with mp.workdps(dps + 10):
        etas = [mp.mpf(e) for e in eta] if isinstance(eta, (list, tuple)) else [mp.mpf(eta)] * T
        if len(etas) != T:
            raise ValueError("per-stage eta list must have length T")
        rho0 = mp.mpf(rho0) if not isinstance(rho0, Fraction) else mp.mpf(rho0.numerator) / rho0.denominator
        delta = 1 - rho0
        deltas, Es, epss = [delta], [], [delta / (2 - delta)]
        collapsed = None
        for t in range(T):
            eta = etas[t]
            if collapsed is not None:
                Es.append(None); deltas.append(None); epss.append(None)
                continue
            if delta < ASYMPTOTIC_DELTA:
                E = E_bounds_bernstein(None, d, dps=dps, delta=delta)[1]
            elif delta <= mp.mpf("1e-3"):
                E = remez_odd(d=d, dps=dps, delta=delta)["E"]
            else:
                E = remez_odd(rho=1 - delta, d=d, dps=dps)["E"]
            Es.append(E)
            delta = (2 * E / (1 + E) + 2 * eta) / (1 + eta)
            if delta >= 1:
                collapsed = t + 1
                deltas.append(None); epss.append(None)
                continue
            deltas.append(delta)
            epss.append(delta / (2 - delta))
        rhos = [None if dl is None else 1 - dl for dl in deltas]
    return dict(d=d, T=T, eta=etas, rho=rhos, delta=deltas, E=Es, eps=epss, collapsed_at=collapsed)


def _phi_gap(rho, d, eta, dps):
    """phi(rho) - rho with phi(rho) = (R_d(rho) - eta)/(1+eta)."""
    return (R_d(rho, d, dps) - eta) / (1 + eta) - rho


def noise_floor(eta, d: int, dps: int = DEFAULT_DPS):
    """Stable fixed point rho* of rho -> (R_d(rho) - eta)/(1+eta) and eps* = (1-rho*)/(1+rho*).
    Returns dict(rho_star, delta_star, eps_star).  (eta = 0: eps* = 0.)"""
    q = _q_of(d)
    with mp.workdps(dps + 10):
        eta = mp.mpf(eta)
        if eta == 0:
            return dict(rho_star=mp.mpf(1), delta_star=mp.mpf(0), eps_star=mp.mpf(0))
        # iterate delta -> (2E/(1+E) + 2 eta)/(1+eta); contraction factor O(eta^q) near the fixed point
        delta = 2 * eta / (1 + eta)
        for _ in range(200):
            E = E_d(1 - delta, d, dps)
            new = (2 * E / (1 + E) + 2 * eta) / (1 + eta)
            if new >= 1:
                return dict(rho_star=None, delta_star=None, eps_star=None)
            if abs(new - delta) <= mp.mpf(10) ** (-(dps - 2)) * delta:
                delta = new
                break
            delta = new
        return dict(rho_star=1 - delta, delta_star=delta, eps_star=delta / (2 - delta))


def s_d(d: int, dps: int = DEFAULT_DPS):
    """s_d = lim_{rho->0} (1 - E_d(rho))/rho = 2 lim R_d(rho)/rho  (closed forms, d = 3, 5, 7):
         s_3 = 3 sqrt(3)
         s_5 = positive root of 64 s^3 + 400 s^2 - 4375 s - 31250
         s_7 = sqrt(343 (63 + 8 sqrt(21)) / 243)"""
    with mp.workdps(dps + 10):
        if d == 1:
            return mp.mpf(2)
        if d == 3:
            return 3 * mp.sqrt(3)
        if d == 5:
            return mp.findroot(lambda z: 64 * z ** 3 + 400 * z ** 2 - 4375 * z - 31250, mp.mpf("8.5143"))
        if d == 7:
            return mp.sqrt(mp.mpf(343) * (63 + 8 * mp.sqrt(21)) / 243)
        vals = [(1 - remez_odd(mp.mpf(10) ** (-k), d, dps=dps)["E"]) * mp.mpf(10) ** k for k in (10, 12)]
        return vals[1] + (vals[1] - vals[0]) / 99


def _secant(f, x0, dps):
    """Secant iteration in log(x) from a good initial guess; returns None if it does not settle."""
    t0, t1 = mp.log(x0), mp.log(x0) + mp.mpf("0.02")
    f0, f1 = f(mp.exp(t0)), f(mp.exp(t1))
    tol = mp.mpf(10) ** (-(dps - 4))
    for _ in range(60):
        if f1 == f0:
            break
        t2 = t1 - f1 * (t1 - t0) / (f1 - f0)
        if abs(t2 - t1) > 5:
            return None
        t0, f0, t1 = t1, f1, t2
        f1 = f(mp.exp(t1))
        if abs(t1 - t0) <= tol:
            return mp.exp(t1)
    return None


def rho_min_cert(eta, d: int, dps: int = 40):
    """rho_min with R_d(rho_min) = eta  (first-stage certified lower endpoint hits 0);
    kappa_cert = 1/rho_min  ~  s_d/(2 eta)."""
    with mp.workdps(dps + 10):
        eta = mp.mpf(eta)
        if eta == 0:
            return mp.mpf(0)
        f = lambda r: R_d(r, d, dps) - eta
        r = _secant(f, 2 * eta / s_d(d, dps), dps)
        if r is None or not (0 < r < 1):
            r = _bisect(f, mp.mpf(10) ** (-12), mp.mpf("0.999"), dps)
        return r


def rho_unstable(eta, d: int, dps: int = 40):
    """Unstable (lower) fixed point of phi(rho) = (R_d(rho) - eta)/(1+eta): below it the certified
    ratio decreases at every stage (no chain of any length improves on the identity certificate),
    above it the greedy chain converges to the noise floor.  kappa_conv = 1/rho_unstable
    ~ (s_d/2 - 1)/eta.  Returns None when phi(rho) < rho everywhere (eta too large)."""
    with mp.workdps(dps + 10):
        eta = mp.mpf(eta)
        if eta == 0:
            return mp.mpf(0)
        f = lambda r: _phi_gap(r, d, eta, dps)
        r = _secant(f, eta / (s_d(d, dps) / 2 - 1), dps)
        if r is not None and 0 < r < mp.mpf("0.5") and f(r * mp.mpf("1.05")) > 0 > f(r * mp.mpf("0.95")):
            return r
        grid = [mp.mpf(10) ** (-k / mp.mpf(4)) for k in range(1, 40)]
        pos = [g for g in grid if f(g) > 0]
        if not pos:
            return None
        return _bisect(f, mp.mpf(10) ** (-12), min(pos), dps)


def _bisect(f, lo, hi, dps):
    flo = f(lo)
    for _ in range(int(3.4 * dps) + 20):
        mid = mp.sqrt(lo * hi) if hi / lo > 4 else (lo + hi) / 2
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
        if (hi - lo) <= mp.mpf(10) ** (-(dps - 3)) * hi:
            break
    return (lo + hi) / 2


def mixed_precision_schedule(rho0, d: int, T: int, eta_fine, eta_coarse, margin=4, dps: int = 40):
    """Per-stage noise levels for a two-precision chain: stage t runs at eta_coarse as soon as the
    current certified ratio satisfies rho_t >= margin * rho_unstable(eta_coarse, d) (so that the coarse
    stage still gains a healthy factor), otherwise at eta_fine.  Returns (etas, recursion dict)."""
    with mp.workdps(dps + 10):
        ef, ec = mp.mpf(eta_fine), mp.mpf(eta_coarse)
        thr = margin * rho_unstable(ec, d, dps=30)
        rho = mp.mpf(rho0) if not isinstance(rho0, Fraction) else mp.mpf(rho0.numerator) / rho0.denominator
        etas = []
        for _ in range(T):
            e = ec if rho >= thr else ef
            etas.append(e)
            rho = (R_d(rho, d, dps) - e) / (1 + e)
            if rho <= 0:
                etas += [ef] * (T - len(etas))
                break
    return etas, greedy_recursion(rho0, d, T, etas, dps=dps)


# ----------------------------------------------------------------------------------------
# gauges and the mp greedy chain
# ----------------------------------------------------------------------------------------
def to_gauge(coeffs, E, eta=0, gauge: str = "upper", final: bool = False, u=1):
    """Rescale a raw Remez optimum P (max 1+E, min 1-E on [rho,1]) to a stage polynomial on [l,u]:
        p(x) = lam * P(x/u),
      gauge 'symmetric' : lam = 1                       (image [1-E, 1+E])
      gauge 'upper'     : lam = 1/((1+eta)(1+E))        (max p = 1/(1+eta); perturbed spectrum in (0,1])
    The final stage always uses lam = 1, which makes the certified interval
    [1-E-eta(1+E), 1+E+eta(1+E)] symmetric about 1."""
    lam = 1
    if gauge == "upper" and not final:
        lam = 1 / ((1 + eta) * (1 + E))
    elif gauge not in ("upper", "symmetric"):
        raise ValueError(gauge)
    out = []
    uk = u
    for k, ck in enumerate(coeffs):
        out.append(lam * ck / uk)
        uk = uk * u * u
    return out


def greedy_chain(rho0, d: int, T: int, eta=0, dps: int = DEFAULT_DPS, gauge: str = "upper"):
    """Greedy (stage-wise Remez) chain in mp arithmetic.

    Returns dict with 'stages': list of dicts
        l, u        : certified interval the stage is designed for (u = 1 in the 'upper' gauge)
        rho         : l/u,   E : E_d(rho),   coeffs : [c1, c3, ..] in the requested gauge
        a, b        : min / max of the stage polynomial on [l,u]
        alt         : alternation points (in the stage's own x variable)
    and 'eps' (certified final error), 'rho_T', 'collapsed_at'."""
    stages = []
    with mp.workdps(dps + 10):
        eta_m = mp.mpf(eta)
        l = mp.mpf(rho0) if not isinstance(rho0, Fraction) else mp.mpf(rho0.numerator) / rho0.denominator
        u = mp.mpf(1)
        collapsed = None
        for t in range(T):
            final = t == T - 1
            rho = l / u
            if rho <= 0:
                collapsed = t
                break
            res = remez_odd(rho, d, dps=dps)
            E = res["E"]
            c = to_gauge(res["coeffs"], E, eta_m, gauge=gauge, final=final, u=u)
            lam = 1 if (final or gauge == "symmetric") else 1 / ((1 + eta_m) * (1 + E))
            a, b = lam * (1 - E), lam * (1 + E)
            stages.append(dict(t=t, l=l, u=u, rho=rho, E=E, E_lo=res["E_lo"], E_hi=res["E_hi"], coeffs=c,
                               a=a, b=b, alt=[x * u for x in res["alt"]], final=final))
            l, u = a - eta_m * b, (1 + eta_m) * b
        if collapsed is None and l <= 0:
            collapsed = T
        if collapsed is None:
            rho_T = l / u
            eps = (1 - rho_T) / (1 + rho_T)
        else:
            rho_T, eps = None, None
    return dict(d=d, T=T, eta=eta_m, rho0=stages[0]["rho"] if stages else None, stages=stages,
                final_interval=(l, u), rho_T=rho_T, eps=eps, collapsed_at=collapsed, gauge=gauge)


# ----------------------------------------------------------------------------------------
# exact rational certification (no floating point, no sampling)
# ----------------------------------------------------------------------------------------
def _poly_trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def _poly_rem(a, b):
    a = list(a)
    b = _poly_trim(b)
    while len(a) >= len(b) and any(v != 0 for v in a):
        a = _poly_trim(a)
        if len(a) < len(b):
            break
        f = a[-1] / b[-1]
        sh = len(a) - len(b)
        for i, bv in enumerate(b):
            a[i + sh] -= f * bv
        a.pop()
        if not a:
            a = [Fraction(0)]
            break
    return _poly_trim(a)


def _sturm_chain(g):
    g = _poly_trim(g)
    dg = _poly_trim([k * g[k] for k in range(1, len(g))]) if len(g) > 1 else [Fraction(0)]
    chain = [g, dg]
    while len(chain[-1]) > 1 or chain[-1][0] != 0:
        r = _poly_rem(chain[-2], chain[-1])
        if all(v == 0 for v in r):
            break
        chain.append([-v for v in r])
        if len(chain[-1]) == 1:
            break
    return [c for c in chain if any(v != 0 for v in c)]


def _sign_var(chain, y):
    signs = []
    for pol in chain:
        v = _horner(pol, y)
        if v != 0:
            signs.append(v > 0)
    return sum(1 for i in range(len(signs) - 1) if signs[i] != signs[i + 1])


def _isolate_roots(g, A: Fraction, B: Fraction):
    """Isolating intervals (a,b) (open, g(a) g(b) != 0) for the distinct real roots of g in (A,B).
    Exact (Sturm).  Roots exactly at A or B are deflated first (they are endpoints anyway)."""
    g = _poly_trim([Fraction(v) for v in g])
    if len(g) == 1:
        return []
    for end in (A, B):
        while len(g) > 1 and _horner(g, end) == 0:
            # synthetic division by (y - end)
            n = len(g) - 1
            qv = [Fraction(0)] * n
            acc = g[n]
            for k in range(n - 1, -1, -1):
                qv[k] = acc
                acc = g[k] + acc * end
            g = _poly_trim(qv)
    if len(g) == 1:
        return []
    chain = _sturm_chain(g)
    out = []
    stack = [(A, B, _sign_var(chain, A), _sign_var(chain, B))]
    while stack:
        a, b, va, vb = stack.pop()
        n = va - vb
        if n == 0:
            continue
        if n == 1:
            out.append((a, b))
            continue
        m = (a + b) / 2
        while _horner(g, m) == 0:           # avoid landing exactly on a root
            m = (m + b) / 2 if (m + b) / 2 != m else (a + m) / 2
        vm = _sign_var(chain, m)
        stack.append((a, m, va, vm))
        stack.append((m, b, vm, vb))
    return sorted(out), g, chain


def _refine_root(g, chain, a: Fraction, b: Fraction, bits: int):
    """Shrink an isolating interval to relative width 2^-bits (exact bisection)."""
    ga, gb = _horner(g, a), _horner(g, b)
    use_sign = ga * gb < 0
    va = None if use_sign else _sign_var(chain, a)
    target = Fraction(1, 2 ** bits) * max(abs(a), abs(b), Fraction(1, 2 ** 64))
    # snap midpoints to dyadic rationals to keep denominators small
    while b - a > target:
        m = (a + b) / 2
        gm = _horner(g, m)
        if gm == 0:
            w = (b - a) / 4
            a, b = m - w, m + w
            if use_sign:
                ga, gb = _horner(g, a), _horner(g, b)
            continue
        if use_sign:
            if (gm > 0) == (ga > 0):
                a, ga = m, gm
            else:
                b, gb = m, gm
        else:
            vm = _sign_var(chain, m)
            if va - vm >= 1:
                b = m
            else:
                a, va = m, vm
    return a, b


def _sqrt_down(fr: Fraction, bits: int) -> Fraction:
    n = (fr.numerator << (2 * bits)) // fr.denominator
    return Fraction(math.isqrt(n), 1 << bits)


def _sqrt_up(fr: Fraction, bits: int) -> Fraction:
    n = -((-fr.numerator << (2 * bits)) // fr.denominator)
    s = math.isqrt(n)
    if s * s < n:
        s += 1
    return Fraction(s, 1 << bits)


def poly_range_exact(coeffs, lo, hi, bits: int = 200):
    """Rigorous enclosure of min and max of the odd polynomial p on [lo,hi] (0 <= lo < hi).

    Pure exact rational arithmetic: the real roots of p' in (lo,hi) are counted and isolated by a
    Sturm chain (in y = x^2), refined by bisection to 2^-bits, and the critical *value* is enclosed
    by  p(xa) +- D2*(xb-xa)^2  with D2 >= sup|p''| an exact bound (p' vanishes inside [xa,xb]).
    Returns dict(min_lo, min_hi, max_lo, max_hi, crit=[(xa,xb,p(xa))...], p_lo, p_hi, argmin, argmax)
    with  min_lo <= min p <= min_hi  and  max_lo <= max p <= max_hi  (Fractions)."""
    c = [to_frac(v) for v in coeffs]
    lo, hi = to_frac(lo), to_frac(hi)
    if not (0 <= lo < hi):
        raise ValueError("need 0 <= lo < hi")
    g = pderiv_y(c)
    iso = _isolate_roots(g, lo * lo, hi * hi)
    crit = []
    D = sum(abs(gk) * hi ** (2 * k) for k, gk in enumerate(g))   # >= sup_[0,hi] |p'|
    # D2 >= sup_[0,hi] |p''|.  If x* in [xa,xb] is a critical point then p'(x*) = 0, so
    # |p'(t)| <= D2 |t - x*| and |p(xa) - p(x*)| <= D2 (xb - xa)^2  (second-order enclosure).
    D2 = sum(2 * k * abs(gk) * hi ** (2 * k - 1) for k, gk in enumerate(g) if k >= 1)
    if iso:
        intervals, g_red, chain = iso
        for (a, b) in intervals:
            a, b = _refine_root(g_red, chain, a, b, bits)
            xa = max(_sqrt_down(a, bits + 8), lo)
            xb = min(_sqrt_up(b, bits + 8), hi)
            crit.append((xa, xb, peval(c, xa)))
    p_lo, p_hi = peval(c, lo), peval(c, hi)
    cand = [(p_lo, Fraction(0), lo), (p_hi, Fraction(0), hi)] + [(v, D2 * (xb - xa) ** 2, xa) for (xa, xb, v) in crit]
    min_lo = min(v - w for v, w, _ in cand)
    min_hi = min(v for v, w, _ in cand)
    max_hi = max(v + w for v, w, _ in cand)
    max_lo = max(v for v, w, _ in cand)
    argmin = min(cand, key=lambda t: t[0])[2]
    argmax = max(cand, key=lambda t: t[0])[2]
    return dict(min_lo=min_lo, min_hi=min_hi, max_lo=max_lo, max_hi=max_hi, crit=crit, p_lo=p_lo, p_hi=p_hi,
                argmin=argmin, argmax=argmax, n_crit=len(crit), D=D)


def certify_bracket(coeffs, lo, hi, bits: int = 200):
    """Exact-rational certificate for a stage polynomial p on [lo,hi] (any gauge).

    Returns dict (all Fractions):
      a_lo,a_hi,b_lo,b_hi : enclosures of a = min p, b = max p on [lo,hi]
      sup_err_lo/hi       : enclosure of sup_[lo,hi] |p - 1|  (exact maximum, from endpoints and the
                            Sturm-isolated roots of p'; no sampling)
      E_hi                : (b_hi - a_lo)/(b_hi + a_lo)  >= E_d(lo/hi)   (p rescaled is a competitor)
      E_lo                : de la Vallee-Poussin lower bound for E_d(lo/hi): min_j |p(x_j) - lam|/lam
                            over the q+2 points {lo, critical points, hi} if p - lam alternates there
                            (lam = rational mid-level), else 0
      alternation         : True iff exactly q interior critical points and the errors alternate
      pattern_ok          : True iff p(lo) is the low level and p(hi) is high (q even) / low (q odd)
      crit                : rational enclosures of the interior critical points
    Hence  E_lo <= E_d(lo/hi) <= E_hi  rigorously, for the exact rational numbers lo, hi."""
    c = [to_frac(v) for v in coeffs]
    lo, hi = to_frac(lo), to_frac(hi)
    q = len(c) - 1
    rng = poly_range_exact(c, lo, hi, bits=bits)
    a_lo, a_hi, b_lo, b_hi = rng["min_lo"], rng["min_hi"], rng["max_lo"], rng["max_hi"]
    sup_hi = max(b_hi - 1, 1 - a_lo)
    sup_lo = max(b_lo - 1, 1 - a_hi)
    E_hi = (b_hi - a_lo) / (b_hi + a_lo) if a_lo > 0 else Fraction(1)
    pts = [lo] + [xa for (xa, xb, v) in rng["crit"]] + [hi]
    vals = [rng["p_lo"]] + [v for (xa, xb, v) in rng["crit"]] + [rng["p_hi"]]
    lam = (a_hi + b_lo) / 2
    devs = [v - lam for v in vals]
    alternation = (len(pts) == q + 2) and all(devs[j] * devs[j + 1] < 0 for j in range(len(devs) - 1))
    E_lo = min(abs(dv) for dv in devs) / lam if (alternation and lam > 0) else Fraction(0)
    pattern_ok = bool(alternation and devs[0] < 0 and ((devs[-1] > 0) == (q % 2 == 0)))
    return dict(a_lo=a_lo, a_hi=a_hi, b_lo=b_lo, b_hi=b_hi, sup_err_lo=sup_lo, sup_err_hi=sup_hi,
                E_lo=E_lo, E_hi=E_hi, alternation=alternation, pattern_ok=pattern_ok,
                crit=[(xa, xb) for (xa, xb, v) in rng["crit"]], n_crit=rng["n_crit"], lam=lam)


def weyl_step_exact(coeffs, l, u, eta, bits: int = 200):
    """One step of the Weyl interval model in exact arithmetic: returns rigorous (l_next, u_next)
    Fractions with  l_next <= a - eta*b  and  u_next >= (1+eta)*b, plus the range enclosure."""
    eta = to_frac(eta)
    rng = poly_range_exact(coeffs, l, u, bits=bits)
    return rng["min_lo"] - eta * rng["max_hi"], (1 + eta) * rng["max_hi"], rng


# ----------------------------------------------------------------------------------------
# float64 chains with exact certification, JSON I/O
# ----------------------------------------------------------------------------------------
def _dec(x, digits: int = 20) -> str:
    if isinstance(x, Fraction):
        x = frac_to_mpf(x, digits + 10)
    with mp.workdps(digits + 5):
        return mp.nstr(mp.mpf(x), digits, min_fixed=-5, max_fixed=5)


def cancellation_factor(coeffs, u, b) -> Fraction:
    """Lambda = (sum_k |c_k| u^(2k+1)) / b : ratio of the absolute-value polynomial at the upper
    endpoint to the stage maximum (a proxy for term-wise cancellation in X+ = sum c_k A^k X)."""
    c = [to_frac(v) for v in coeffs]
    u = to_frac(u)
    return sum(abs(ck) * u ** (2 * k + 1) for k, ck in enumerate(c)) / to_frac(b)


def build_f64_chain(rho0, d: int, T: int, eta=0.0, dps: int = DEFAULT_DPS, safety_bits: int = 50):
    """Greedy chain with float64 coefficients in the upper-anchored gauge, designed stage by stage on
    exactly certified float64 intervals:

      * stage t is the Remez optimum for [l_t, 1] (l_t a float64), scaled by
        lam_t = (1 - 2^-safety_bits)/((1+eta)(1+E_t)) and rounded to float64 (non-final stages);
        exact rational arithmetic then proves (1+eta) max_[l_t,1] p_t <= 1, so u_{t+1} = 1;
      * l_{t+1} = float64 rounded *down* from the exact lower bound of a_t - eta b_t;
      * the final stage is the raw Remez optimum (certified interval symmetric about 1 up to rounding).

    Returns a JSON-serialisable dict (see chains.json)."""
    eta_list = [float(e) for e in eta] if isinstance(eta, (list, tuple)) else [float(eta)] * T
    if len(eta_list) != T:
        raise ValueError("per-stage eta list must have length T")
    uniform = all(e == eta_list[0] for e in eta_list)
    rho0_fr = to_frac(rho0)
    l = frac_to_float_down(rho0_fr)       # largest float64 <= rho0, so [l,1] contains [rho0,1]
    rho0 = l
    u = 1.0
    stages = []
    status = "certified"
    for t in range(T):
        final = t == T - 1
        eta_f = eta_list[t]
        eta_fr = Fraction(eta_f)
        if not (l > 0):
            status = f"collapsed_before_stage_{t}"
            break
        res = remez_odd(l, d, dps=dps)           # float l is an exact rational
        E = res["E"]
        # non-final stages: shrink by (1 - 2^-sb) until exact arithmetic proves (1+eta) max p_t <= 1 for
        # the *rounded* float64 coefficients (rounding moves max p_t by up to ~Lebesgue * 2^-53)
        for sb in ([None] if final else range(safety_bits, 30, -2)):
            with mp.workdps(dps + 10):
                if final:
                    cm = list(res["coeffs"])
                else:
                    lam = (1 - mp.mpf(2) ** (-sb)) / ((1 + mp.mpf(eta_f)) * (1 + E))
                    cm = [lam * ck for ck in res["coeffs"]]
            cf = [float(v) for v in cm]
            # exact certificate of the *stored* polynomial on [l,1]
            cert = certify_bracket(cf, l, u)
            if final or (1 + eta_fr) * cert["b_hi"] <= 1:
                break
        mp_cert = certify_bracket(res["coeffs"], l, u)     # bracket of E_d(l) from the mp optimum
        l_next = cert["a_lo"] - eta_fr * cert["b_hi"]
        u_next = (1 + eta_fr) * cert["b_hi"]
        A_up = _log_deriv(cf, Fraction(u))
        A_lo = _log_deriv(cf, Fraction(l))
        st = dict(
            t=t, final=final, eta=eta_f, eta_hex=eta_f.hex(),
            l_hex=float(l).hex(), u_hex=float(u).hex(), l_dec=_dec(Fraction(l)), u_dec=_dec(Fraction(u)),
            rho_dec=_dec(Fraction(l) / Fraction(u)),
            coeffs_hex=[v.hex() for v in cf],
            coeffs_dec=[_dec(v) for v in cm],
            coeffs_f64=cf,
            E_bracket_dec=[_dec(mp_cert["E_lo"], 25), _dec(mp_cert["E_hi"], 25)],
            E_f64=float(E),
            stored_poly_E_bracket_dec=[_dec(cert["E_lo"], 20), _dec(cert["E_hi"], 20)],
            a_enclosure_dec=[_dec(cert["a_lo"], 20), _dec(cert["a_hi"], 20)],
            b_enclosure_dec=[_dec(cert["b_lo"], 20), _dec(cert["b_hi"], 20)],
            alt_points_dec=[_dec(x, 20) for x in res["alt"]],
            alternation=bool(cert["alternation"]), pattern_ok=bool(cert["pattern_ok"]),
            cancellation_factor=float(cancellation_factor(cf, u, cert["b_lo"])),
            endpoint_logderiv_upper=float(A_up), endpoint_logderiv_lower=float(A_lo),
            sup_0_u=_dec(cert["b_hi"], 20),
            factored_form=factored_form(cf),
            safety_bits=sb,
        )
        stages.append(st)
        if final:
            lo_T, hi_T = l_next, u_next
            if lo_T <= 0:
                status = "collapsed_at_final_stage"
            break
        if u_next > 1:
            raise RuntimeError("upper-anchor certificate failed; increase safety margin")
        if l_next <= 0:
            status = f"collapsed_after_stage_{t}"
            break
        l = frac_to_float_down(l_next)
        u = 1.0
    out = dict(d=d, T=T, kappa0=float(1 / rho0_fr), rho0_hex=float(rho0).hex(),
               eta=(eta_list[0] if uniform else eta_list),
               eta_hex=(eta_list[0].hex() if uniform else [e.hex() for e in eta_list]),
               gauge="upper-anchored (non-final max p_t <= 1/(1+eta); final symmetric about 1)",
               status=status, stages=stages)
    if status == "certified":
        eps_cert = max(1 - lo_T, hi_T - 1)
        rec = greedy_recursion(float(rho0), d, T, eta_list, dps=dps)
        out.update(final_interval_dec=[_dec(lo_T, 20), _dec(hi_T, 20)],
                   eps_certified_dec=_dec(eps_cert, 20), eps_certified_f64=frac_to_float_up(eps_cert),
                   eps_ideal_recursion_dec=_dec(rec["eps"][-1], 20) if rec["eps"][-1] is not None else None)
    else:
        out.update(final_interval_dec=None, eps_certified_dec=None, eps_certified_f64=None,
                   eps_ideal_recursion_dec=None)
    return out


def _log_deriv(coeffs, x: Fraction) -> Fraction:
    """x p'(x) / p(x) exactly."""
    c = [to_frac(v) for v in coeffs]
    x = to_frac(x)
    return x * _horner(pderiv_y(c), x * x) / peval(c, x)


def certify_stored_chain(chain: dict, bits: int = 160):
    """Re-certify a chain loaded from chains.json using exact rational arithmetic only.

    Propagates the Weyl interval model through the *stored float64 coefficients* starting from
    [rho0, 1] and checks that every stored design interval contains the propagated one.
    Returns dict(ok, eps (Fraction upper bound on the final error), intervals, stage_certs)."""
    l = Fraction(float.fromhex(chain["rho0_hex"]))
    u = Fraction(1)
    ok = True
    certs, intervals = [], []
    for st in chain["stages"]:
        c = [float.fromhex(h) for h in st["coeffs_hex"]]
        eta = Fraction(float.fromhex(st["eta_hex"]))
        l_st, u_st = Fraction(float.fromhex(st["l_hex"])), Fraction(float.fromhex(st["u_hex"]))
        # the stage must have been designed for an interval containing the propagated one
        ok = ok and (l_st <= l) and (u_st >= u) and l_st > 0
        cert = certify_bracket(c, l_st, u_st, bits=bits)
        certs.append(cert)
        intervals.append((l_st, u_st))
        l = cert["a_lo"] - eta * cert["b_hi"]
        u = (1 + eta) * cert["b_hi"]
        if not st["final"]:
            ok = ok and u <= 1 and l > 0
    intervals.append((l, u))
    eps = max(1 - l, u - 1)
    return dict(ok=bool(ok and l > 0), eps=eps, intervals=intervals, stage_certs=certs)


def load_chains(path: str = CHAINS_JSON):
    """Load chains.json; returns the parsed dict.  Use chain_coeffs(chain) for float64 arrays."""
    with open(path) as fh:
        return json.load(fh)


def chain_coeffs(chain: dict):
    """List of np.ndarray([c1, c3, ...]) per stage, decoded bit-exactly from the hex strings."""
    return [np.array([float.fromhex(h) for h in st["coeffs_hex"]]) for st in chain["stages"]]


def find_chain(data: dict, d: int, T: int, kappa0: float, eta: float):
    for ch in data["chains"]:
        if ch["d"] == d and ch["T"] == T and abs(ch["kappa0"] / kappa0 - 1) < 1e-9 and ch["eta"] == eta:
            return ch
    raise KeyError((d, T, kappa0, eta))


def apply_chain_scalar(coeff_list, x):
    """Apply a chain to scalars / numpy arrays (noise-free)."""
    x = np.asarray(x, dtype=np.float64)
    for c in coeff_list:
        x = peval(list(c), x)
    return x


def apply_chain_matrix(coeff_list, X):
    """Reference binary64 matrix form: X+ = c1 X + c3 A X + c5 A^2 X (+ c7 A^3 X), A = X X^T."""
    X = np.asarray(X, dtype=np.float64)
    for c in coeff_list:
        A = X @ X.T
        acc = c[-1] * np.eye(A.shape[0])
        for ck in reversed(list(c[:-1])):
            acc = acc @ A + ck * np.eye(A.shape[0])
        X = acc @ X
    return X


def factored_form(coeffs, dps: int = 30):
    """Cancellation-free product form of a stage polynomial (informational; not used by the
    certificates):   p(x) = lead * x * prod_i (y - z_i) * prod_j ((y - alpha_j)^2 + beta2_j),  y = x^2.
    For the minimax optimum: d=3 -> one real root z > 1;  d=5 -> one complex pair (no real root);
    d=7 -> one real root z > 1 and one complex pair.  Returns floats."""
    with mp.workdps(dps):
        c = [mp.mpf(v) for v in coeffs]
        q = len(c) - 1
        if q == 0:
            return dict(lead=float(c[0]), real_roots_y=[], quad_alpha_beta2=[])
        rts = mp.polyroots(list(reversed(c)), maxsteps=500, extraprec=200)
        real, quad, used = [], [], set()
        for i, z in enumerate(rts):
            if i in used:
                continue
            if abs(mp.im(z)) <= mp.mpf(10) ** (-(dps // 2)) * (1 + abs(z)):
                real.append(float(mp.re(z)))
            else:
                # pair with its conjugate
                jbest = min((j for j in range(len(rts)) if j != i and j not in used),
                            key=lambda j: abs(rts[j] - mp.conj(z)))
                used.add(jbest)
                quad.append((float(mp.re(z)), float(mp.im(z) ** 2)))
            used.add(i)
        return dict(lead=float(c[-1]), real_roots_y=sorted(real), quad_alpha_beta2=quad)


def poly_range_mp(c, lo, hi):
    """(min, max, argmin, argmax) of the odd polynomial on [lo,hi], 0 <= lo < hi, in mp arithmetic,
    from the endpoints and the real roots of p' (no sampling).  hi may exceed the design interval."""
    c = [mp.mpf(v) for v in c]
    lo, hi = mp.mpf(lo), mp.mpf(hi)
    A, W = lo * lo, hi * hi - lo * lo
    cand = [lo, hi] + [mp.sqrt(A + W * s) for s in _real_roots_unit_mp(_shifted_deriv(c, A, W))]
    vals = [peval(c, x) for x in cand]
    i0 = min(range(len(vals)), key=lambda i: vals[i])
    i1 = max(range(len(vals)), key=lambda i: vals[i])
    return vals[i0], vals[i1], cand[i0], cand[i1]


def propagate_interval_mp(coeff_list, lo, hi, eta=0):
    """Weyl interval model through an arbitrary chain in mp arithmetic: list of (l_t, u_t), t=0..T.
    Stops early (shorter list) once the lower endpoint is <= 0."""
    etas = [mp.mpf(e) for e in eta] if isinstance(eta, (list, tuple)) else [mp.mpf(eta)] * len(coeff_list)
    lo, hi = mp.mpf(lo), mp.mpf(hi)
    out = [(lo, hi)]
    for c, e in zip(coeff_list, etas):
        a, b, _, _ = poly_range_mp(c, lo, hi)
        lo, hi = a - e * b, (1 + e) * b
        out.append((lo, hi))
        if lo <= 0:
            break
    return out


# ----------------------------------------------------------------------------------------
# generic interval propagation of an arbitrary chain (float64, used for baselines / overshoot)
# ----------------------------------------------------------------------------------------
def poly_range_f64(c, lo: float, hi: float):
    """(min, max, argmin, argmax) of odd p on [lo,hi] via roots of p' (float64, no sampling)."""
    c = np.asarray(c, dtype=np.float64)
    g = np.array([(2 * k + 1) * c[k] for k in range(len(c))])
    cand = [lo, hi]
    gg = np.trim_zeros(g, "b")
    if len(gg) > 1:
        rts = np.polynomial.polynomial.polyroots(gg)
        for z in rts:
            if abs(z.imag) <= 1e-12 * (1 + abs(z)) and z.real > 0:
                xr = math.sqrt(z.real)
                if lo < xr < hi:
                    cand.append(xr)
    vals = [float(peval(list(c), x)) for x in cand]
    i0, i1 = int(np.argmin(vals)), int(np.argmax(vals))
    return vals[i0], vals[i1], cand[i0], cand[i1]


def propagate_interval_f64(coeff_list, lo: float, hi: float, eta: float = 0.0):
    """Weyl interval model through an arbitrary chain; returns list of (l_t, u_t), t = 0..T."""
    etas = list(eta) if isinstance(eta, (list, tuple)) else [eta] * len(coeff_list)
    out = [(lo, hi)]
    for c, e in zip(coeff_list, etas):
        a, b, _, _ = poly_range_f64(c, lo, hi)
        lo, hi = a - e * b, (1 + e) * b
        out.append((lo, hi))
        if lo <= 0:
            break
    return out
