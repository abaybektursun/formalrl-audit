"""
Engine realisations of one odd quintic/cubic polar stage in the simulated (1,8,7)-operand /
binary32-accumulate matrix engine, with rigorous a-priori error bounds (theorem B1, Lemma R).

Two evaluation schemes for the same stage polynomial p(x) = x h(x^2), h(y) = c1 + c3 y + c5 y^2:

S_H  ("monomial Horner", the standard practice):
        A = mm(X, X^T);  A2 = mm(A, A);  M = c3 A + c5 A2;  X+ = c1 X + mm(M, X)

S_R  ("round once, centred"):
        X~ = rn(X)                       # the ONLY rounding of the iterate in this stage
        A  = mm(X~, X~^T)                # exact Gram of X~ up to binary32 accumulation
        R  = A - c0 I                    # binary32; c0 = centre of the certified spectrum of A
        R2 = mm(R, R)
        M  = g1 R + g2 R2                # = h(A) - h(c0) I
        X+ = g0 X~ + mm(M, X~)           # g0 = h(c0); the axpy uses X~, not X

Both use 2 rectangular (m x m x n) and 1 square (m^3) GEMM.  S_R computes p(X~) -- the exact stage
map of the rounded iterate -- up to errors proportional to ||M|| = sup |h - h(c0)| and ||R||^2, both
of which vanish as the spectrum contracts; S_H's error does not (it stays proportional to
|c3| + |c5|).

All quantities named *_bound are rigorous upper bounds under the assumptions
  (A1) |rn(x) - x| <= u |x| with u = 2^-8 for every operand entry (no overflow/underflow),
  (A2) every binary32 operation satisfies fl(a op b) = (a op b)(1 + t), |t| <= u32 = 2^-24,
       and inner products are accumulated in binary32 in any order (products of two (1,8,7)
       numbers have <= 16 significant bits and are exact in binary32).
"""
from __future__ import annotations
import math
import numpy as np

from float_formats import rn_1_8_7, matmul_1_8_7_acc32 as mm

U187 = 2.0 ** -8      # unit roundoff of round-to-nearest (1,8,7); PROBLEMS.md's "u = 2^-7" is the ulp
U32 = 2.0 ** -24
F32 = np.float32


def gamma(k, u=U32):
    k = max(int(k), 0)
    return k * u / (1.0 - k * u)


# ----------------------------------------------------------------------------- engine stages
def stage_SH(X, c):
    """Monomial-Horner stage in the engine. c = (c1, c3, c5) or (c1, c3)."""
    X = np.asarray(X, dtype=F32)
    A = mm(X, X.T)
    M = F32(c[1]) * A
    if len(c) > 2:
        M = M + F32(c[2]) * mm(A, A)
    return F32(c[0]) * X + mm(M, X)


def stage_SR(X, g, c0):
    """Round-once centred stage in the engine. g = (g0, g1, g2) (g2 may be 0), c0 = centre."""
    Xt = rn_1_8_7(np.asarray(X, dtype=F32))
    A = mm(Xt, Xt.T)
    R = A.copy()
    idx = np.arange(R.shape[0])
    R[idx, idx] = A[idx, idx] - F32(c0)
    M = F32(g[1]) * R
    if len(g) > 2 and g[2] != 0.0:
        M = M + F32(g[2]) * mm(R, R)
    return F32(g[0]) * Xt + mm(M, Xt)


def centred_from_monomial(c, c0):
    """(g0, g1, g2) with h(y) = c1 + c3 y + c5 y^2 = g0 + g1 (y - c0) + g2 (y - c0)^2."""
    c1, c3 = c[0], c[1]
    c5 = c[2] if len(c) > 2 else 0.0
    return (c1 + c3 * c0 + c5 * c0 * c0, c3 + 2.0 * c0 * c5, c5)


def monomial_from_centred(g, c0):
    """Inverse of centred_from_monomial (exact in real arithmetic)."""
    g0, g1 = g[0], g[1]
    g2 = g[2] if len(g) > 2 else 0.0
    return (g0 - g1 * c0 + g2 * c0 * c0, g1 - 2.0 * c0 * g2, g2)


# ----------------------------------------------------------------------------- Lemma R (rigorous bound)
def _sup_abs_quadratic(g1, g2, lo, hi):
    """sup over z in [lo, hi] of |g1 z + g2 z^2| (exact: endpoints + vertex)."""
    f = lambda z: g1 * z + g2 * z * z
    cands = [lo, hi]
    if g2 != 0.0:
        zv = -g1 / (2.0 * g2)
        if lo < zv < hi:
            cands.append(zv)
    return max(abs(f(z)) for z in cands)


def sr_bound(g, c0, l, m, n, u=U187, u32=U32, omega=None):
    """Lemma R.  For X in R^{m x n} with all singular values in [l, 1], the engine stage S_R with
    binary32 parameters (g, c0) returns X+^ with

        sigma_i(X~) in [l', u'] = [l - pre, 1 + pre],      pre = u * w,
        || X+^ - p(X~) ||_2 <= post,

    where w = sqrt(m) (rigorous: ||dX||_2 <= ||dX||_F <= u ||X||_F <= u sqrt(m) ||X||_2) unless a
    calibrated `omega` is supplied (then the result is a MODEL, not a bound).
    Returns dict(pre, post, lp, up, r, supM, first_order)."""
    g0, g1 = float(g[0]), float(g[1])
    g2 = float(g[2]) if len(g) > 2 else 0.0
    w = math.sqrt(m) if omega is None else float(omega)
    wF = math.sqrt(m)                      # Frobenius/spectral conversion used for binary32 terms
    pre = u * w
    lp, up = l - pre, 1.0 + pre
    ylo, yhi = max(lp, 0.0) ** 2, up * up
    r = max(abs(ylo - c0), abs(yhi - c0))
    supM = _sup_abs_quadratic(g1, g2, ylo - c0, yhi - c0)
    XF2 = (wF * (1.0 + u)) ** 2            # >= ||X~||_F^2
    gn, gm, g2c = gamma(n - 1, u32), gamma(m - 1, u32), gamma(2, u32)
    th_R = gn * XF2 + u32 * (r + gn * XF2)                 # ||R^ - R||_2
    e_R = u * w * (r + th_R) + th_R                        # ||rn(R^) - R||_2
    e_2 = 2.0 * r * e_R + e_R ** 2 + gm * ((1.0 + u) * wF * (r + th_R)) ** 2   # ||R2^ - R^2||_2
    e_M = abs(g1) * th_R + abs(g2) * e_2 + g2c * wF * (abs(g1) * (r + th_R) + abs(g2) * (r * r + e_2))
    Mh = supM + e_M                                        # >= ||M^||_2
    P2 = (Mh + u * w * Mh) * up + gm * (1.0 + u) ** 2 * wF * wF * Mh      # >= ||P^||_2
    post = ((e_M + u * w * Mh) * up
            + gm * (1.0 + u) ** 2 * wF * wF * Mh
            + g2c * wF * (abs(g0) * (1.0 + u) + P2))
    first = u * w * up * (supM + 2.0 * abs(g2) * r * r)
    return {"pre": pre, "post": post * (1.0 + 1e-9), "lp": lp, "up": up, "r": r, "supM": supM,
            "first_order": first}


def sh_bound(c, m, n, u=U187, u32=U32, omega=None):
    """Rigorous bound for S_H with ||X||_2 <= 1:  || X+^ - p(X) ||_2 <= bound.
    Same assumptions and the same w = sqrt(m) convention as sr_bound.  (First-order part:
    u w (2|c3| + 6|c5| + 2 ||M||), ||M|| <= |c3| + |c5|.)"""
    c1, c3 = abs(float(c[0])), abs(float(c[1]))
    c5 = abs(float(c[2])) if len(c) > 2 else 0.0
    w = math.sqrt(m) if omega is None else float(omega)
    wF = math.sqrt(m)
    gn, gm, g2c = gamma(n - 1, u32), gamma(m - 1, u32), gamma(2, u32)
    dX = u * w                                             # ||rn(X) - X||_2
    XtF = wF * (1.0 + u)
    e_A = 2.0 * dX + dX * dX + gn * XtF * XtF              # ||A^ - A||_2,  A = X X^T
    A_ = 1.0 + e_A                                         # >= ||A^||_2
    dA = u * w * A_                                        # ||rn(A^) - A^||_2
    e_A2 = 2.0 * (e_A + dA) + (e_A + dA) ** 2 + gm * ((1.0 + u) * wF * A_) ** 2   # ||A2^ - A^2||_2
    Mn = c3 + c5                                           # >= ||M||_2
    e_M = c3 * e_A + c5 * e_A2 + g2c * wF * (c3 * A_ + c5 * (1.0 + e_A2))
    Mh = Mn + e_M
    dM = u * w * Mh
    prod = (e_M + dM) * (1.0 + dX) + Mn * dX + gm * (1.0 + u) * wF * Mh * XtF
    P2 = Mh * (1.0 + u * w) * (1.0 + dX) + gm * (1.0 + u) * wF * Mh * XtF
    bound = prod + g2c * wF * (c1 + P2)
    first = u * w * (2.0 * c3 + 6.0 * c5 + 2.0 * Mn)
    return {"bound": bound * (1.0 + 1e-9), "first_order": first}


def to_f32(v):
    return float(np.float32(v))


# ----------------------------------------------------------------------------- certified chain design
from fractions import Fraction


def _frac(x):
    return Fraction(float(x))


def _range_exact(c_frac, lo, hi):
    """Rigorous (min_lo, max_hi) of the odd polynomial with Fraction coefficients on [lo, hi]
    (exact rational Sturm isolation from b1_chainlib; no floating point)."""
    from b1_chainlib import poly_range_exact
    rng = poly_range_exact(c_frac, Fraction(lo), Fraction(hi), bits=80)
    return rng["min_lo"], rng["max_hi"]


def certify_stage_sr(g, c0, rho, m, n, omega=None):
    """Rigorous certified output interval of one S_R stage with binary32 parameters (g, c0) for any
    input with singular values in [rho, 1].  Returns (lo, hi, info); lo may be <= 0 (no certificate)."""
    # calibrated mode (omega given) is a MODEL: binary32 accumulation is treated as exact
    bnd = sr_bound(g, c0, rho, m, n, omega=omega, u32=(U32 if omega is None else 0.0))
    if bnd["lp"] <= 0.0:
        return None, None, bnd
    g0, g1 = _frac(g[0]), _frac(g[1])
    g2 = _frac(g[2]) if len(g) > 2 else Fraction(0)
    cc = _frac(c0)
    c_ex = [g0 - g1 * cc + g2 * cc * cc, g1 - 2 * cc * g2, g2]      # exact monomial coefficients
    lp, up = _frac(bnd["lp"]), _frac(bnd["up"])
    a_lo, _ = _range_exact(c_ex, lp, up)
    _, b_hi = _range_exact(c_ex, Fraction(0), up)
    post = _frac(bnd["post"])
    return float(a_lo - post), float(b_hi + post), bnd


def certify_stage_sh(c, rho, m, n, omega=None):
    """Rigorous certified output interval of one S_H stage (binary32 coefficients c) for inputs
    with singular values in [rho, 1]."""
    bnd = sh_bound(c, m, n, omega=omega, u32=(U32 if omega is None else 0.0))
    c_ex = [_frac(v) for v in c]
    a_lo, _ = _range_exact(c_ex, _frac(rho), Fraction(1))
    _, b_hi = _range_exact(c_ex, Fraction(0), Fraction(1))
    post = _frac(bnd["bound"])
    return float(a_lo - post), float(b_hi + post), bnd


def design_chain(rho0, T, m, n, scheme="SR", d=5, omega=None, recentre=True):
    """Greedy noise-penalised chain for an m x n input with singular values in [rho0, 1].

    Each stage: solve the NPR LP for the current certified interval [rho, 1] (first-order noise
    functional with ups = u * w, w = sqrt(m) or calibrated omega), round the parameters to binary32,
    shrink them until the certified upper end is <= 1, and certify the output interval with the
    full bound.  With omega=None every interval is rigorous (Lemma R / Lemma H + exact rational
    ranges); with a calibrated omega the intervals are model predictions.
    Returns dict(stages=[...], eps=certified max |sigma - 1| after the last stage or None)."""
    from b1_npr import solve_stage, solve_stage_sr
    w = math.sqrt(m) if omega is None else float(omega)
    ups = U187 * w
    rho, stages = float(rho0), []
    for t in range(T):
        if scheme == "SR":
            st = solve_stage_sr(rho, d=d, ups=ups)
            if st is None:
                break
            c0 = to_f32(st["centre"])
            par = [to_f32(v) for v in centred_from_monomial(st["coeffs"], c0)]
            cert = lambda p_: certify_stage_sr(p_, c0, rho, m, n, omega=omega)
        else:
            st = solve_stage(rho, d=d, ups=ups, w=[0.0, 4.0, 8.0][: (d + 1) // 2])
            c0 = None
            par = [to_f32(v) for v in st["coeffs"]]
            cert = lambda p_: certify_stage_sh(p_, rho, m, n, omega=omega)
        lo, hi, info = cert(par)
        for _ in range(6):                      # shrink so that the certified top is <= 1
            if hi is None or hi <= 1.0:
                break
            s = (1.0 - 2.0 ** -18) / hi
            par = [to_f32(v * s) for v in par]
            lo, hi, info = cert(par)
        if lo is None or hi is None or hi > 1.0 or lo <= rho:
            break                               # no certified progress: stop (stall / horizon)
        stages.append({"scheme": scheme, "rho_in": rho, "params": par, "centre": c0,
                       "lo": lo, "hi": hi, "post": info.get("post", info.get("bound")),
                       "pre": info.get("pre", 0.0)})
        rho = lo
    if not stages:
        return {"stages": [], "eps": None, "m": m, "n": n, "scheme": scheme, "rho0": rho0}
    last = stages[-1]
    eps = max(1.0 - last["lo"], last["hi"] - 1.0)
    if recentre:
        # rescale the final stage so that the certified interval is (nearly) symmetric about 1
        rho_in = last["rho_in"]
        s = 2.0 / (last["lo"] + last["hi"])
        par = [to_f32(v * s) for v in last["params"]]
        if scheme == "SR":
            lo, hi, info = certify_stage_sr(par, last["centre"], rho_in, m, n, omega=omega)
        else:
            lo, hi, info = certify_stage_sh(par, rho_in, m, n, omega=omega)
        last.update({"params": par, "lo": lo, "hi": hi, "recentred": True})
        eps = max(1.0 - lo, hi - 1.0)
    return {"stages": stages, "eps": eps, "m": m, "n": n, "scheme": scheme, "rho0": rho0,
            "omega": omega, "d": d}


def run_chain(X0, chain):
    """Execute a designed chain in the engine; returns the list of iterates X_1..X_T (binary32)."""
    X, out = np.asarray(X0, dtype=F32), []
    for st in chain["stages"]:
        X = stage_SR(X, st["params"], st["centre"]) if st["scheme"] == "SR" else stage_SH(X, st["params"])
        out.append(X)
    return out
