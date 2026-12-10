"""F6 drop-in: certified a-posteriori extrapolation certificate for RMS-normalised tanh blocks (spec f6-theorist v1 /
v1.1, scratch/coord-3/wave5/f6/PART_F6.md; closes THM-F1 GAP 2).  Block F(u) = W2 tanh(W1 u + b1) + b2 (W1: r x d).
Post-norm Phi(u) = Pi(u + F(u)), Pi(y) = sqrt(d) y/|y|; kappa(u) = ||DPhi(u) P_u||_2.  Deterministic primitives (weight
Grams, rounding radii, exact m tier, L(R), L_pre) live in impl/f6_exact_kappa.py.
    out = certify(W1, W2, u, p=1, b1, b2, grams=weight_grams(W1, W2), tier="auto", delta=1e-9, auto_p=False)
(1) m >= kappa(ubar): tier "exact" (d <= D_EXACT = 4096; DETERMINISTIC, delta 0; m/kappa - 1 <= 2e-9) or "lanczos"
    (PART_F6 Prop 2; PROBABILISTIC with failure probability delta over the random probe only: m_low = sqrt(xi) <= kappa
    always, kappa <= m = sqrt(F xi) w.p. >= 1 - delta; F = min(F_B5, F_KW), sqrt F = 1.087 at k = 32, delta = 1e-9,
    d = 1024; rerun at k = 64 when m_low > 0.9, delta_total = 2 delta).  The p-step chain norm m_p is always Lanczos.
(2) L(R) = sqrt(d) n1 n2 T(R)/Y + (2/sqrt3) sqrt(d) a^2/Y^2 + erad/(sqrt(d) Y) (Thm 1, local tanh''; sharp to 0.998).
(3) p = 1: THM-F1 A5.3 + Cor 1.3 (upward search on R): certified => unique u* in C_{r-}(ubar), dist(Phi^k ubar, u*) <=
    q^k r_-, ||M^k|| <= q^k, rho(M) <= q at u*, for every P_eval > P_train.  p > 1: Thm 3 (Psi = Phi^p, one shared m0):
    rho(M) <= q_p^(1/p), ||M^(ap+j)|| <= q_p^a ||M||_ub^j, sup_k ||M^k|| <= max(1, ||M||_ub)^(p-1).  Needed when
    ||M|| >= 1 > rho(M) (non-normal; terminal-trained blocks sit at ||M|| ~ 0.99): p = 1 can never fire there.
    auto_p: retry p = 4 when p = 1 fails with m_low >= 0.9 or m >= 1.  Output "reason": ok | kappa>=1 (try p>1) | m>=1 |
    h>=1 | y_lo<=0 | cap>quarter circle | no consistent R.
SUFFICIENT, NOT NECESSARY (a converging loop may stay uncertified).  Practical rule (PART_F6 Table T): trained loops are
not converged enough at P_train; run to P_c ~ P_train + 14 at evaluation time, certify there (p = 4), and the bound
covers every P_eval >= P_c.  Phi(ubar) and the p-step chain are RECOMPUTED in binary64 with explicit rounding radii:
(1,8,7) state storage moves u_P by ~2^-8 sqrt d and cannot be certified at d >= 1024 (PART_F6 Sec. 6), so never measure
s on a low-precision tape.  Pre-norm: only L_pre (Thm 1'); a geometric A5.3 analogue is a GAP (algebraic rates).
Offline / evaluation-time only (never on the forward path): zero regression at N = 1024.  Cost (r = d/4): grams 6 d r^2
once per checkpoint; exact tier 29.3 r^3 per input (472 forward steps at d = 1024); Lanczos 2k products (64 forward
steps at k = 32, every d); p-step + 2 p kp products.  numpy, binary64.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f1_contractivity_extrapolation_halting import lyapunov_certificate  # noqa: E402
from f6_exact_kappa import (C2, CPI2, U64, _gam, _nb, _up, block_forward, forward_radii, geodesic,  # noqa: E402,F401
                            kappa_bound, lipschitz_bound, lipschitz_prenorm, postnorm_step, tau_sup, weight_grams)

ETA_M = 1e-9                                # slack reserved on m for the rounding of the certified point itself
D_EXACT = 4096                              # tier "auto": exact for d <= D_EXACT, Lanczos above (PART_F6 Sec. 3)
K_LANCZOS, K1_PSTEP, DELTA = 32, 64, 1e-9


def tangent_ops(W1, W2, u, b1=None, b2=None):
    """Matrix-free K v = c0 P_y (v' + W2 (D (W1 v'))), v' = P_u v, and K^T (one JVP / VJP each)."""
    a, t, y = block_forward(W1, W2, u, b1, b2)
    with np.errstate(over="ignore"):
        D = 1.0 / np.cosh(a) ** 2
    yh, uh, c0 = y / _nb(y), u / _nb(u), math.sqrt(u.size) / _nb(y)

    def K(v):
        p = v - uh * (uh @ v)
        w = p + W2 @ (D * (W1 @ p))
        return c0 * (w - yh * (yh @ w))

    def Kt(w):
        q = w - yh * (yh @ w)
        p = q + W1.T @ (D * (W2.T @ q))
        return c0 * (p - uh * (uh @ p))
    return K, Kt


def lanczos_factor(k, n, delta):
    """F = min(F_B5, F_KW) with kappa^2 <= F xi w.p. >= 1 - delta (fixed before seeing data); eps = pi delta^2/(2n)."""
    eps = math.pi * delta * delta / (2.0 * n)
    s = np.linspace(1e-6, 0.999, 4000)
    e = np.exp(-2.0 * np.minimum((k - 1) * np.arccosh((1 + s) / (1 - s)), 700.0))     # 1/T_{k-1}^2 = 4e/(1+e)^2
    best = float(np.max(1.0 - s - (1.0 - eps) / eps * 4.0 * e / (1.0 + e) ** 2))
    kw = (math.log(1.648 * math.sqrt(n) / delta) / (2 * k - 1)) ** 2
    return min(1.0 / best if best > 0 else math.inf, 1.0 / (1.0 - kw) if kw < 1 else math.inf)


def ritz_top(G, x, k):
    """Top Ritz value of k-step Lanczos (two full reorthogonalisation passes, binary64) on PSD G from x (<= lam_max)."""
    Q, al, be, q = np.zeros((k, x.size)), [], [], x / np.linalg.norm(x)
    for j in range(k):
        Q[j], w = q, G(q)
        al.append(float(q @ w))
        for _ in range(2):
            w = w - Q[:j + 1].T @ (Q[:j + 1] @ w)
        b = _nb(w)
        if j == k - 1 or b <= 1e-14 * max(abs(al[-1]), 1e-300):
            break
        be.append(b)
        q = w / b
    nb_ = len(al) - 1
    return float(np.linalg.eigvalsh(np.diag(al) + np.diag(be[:nb_], 1) + np.diag(be[:nb_], -1))[-1])


def m_lanczos(ops, u, k=K_LANCZOS, delta=DELTA, seed=0):
    """Tier "lanczos" on the chain ops = [(K_0, K_0^T), ...] (one pair: kappa(u)): (m, m_low)."""
    x = np.random.default_rng(seed).standard_normal(u.size)
    x -= u * (u @ x) / (u @ u)

    def G(v):
        for K, _ in ops:
            v = K(v)
        for _, Kt in reversed(ops):
            v = Kt(v)
        return v

    xi = max(ritz_top(G, x, k), 0.0)
    return math.sqrt(xi * lanczos_factor(k, u.size - 1, delta) * (1 + 1e-10)), math.sqrt(xi * (1 - 1e-10))


def kappa_upper(W1, W2, u, b1=None, b2=None, grams=None, tier="auto", k=K_LANCZOS, delta=DELTA, seed=0):
    """(m >= kappa(Pi(u)), m_low, delta_total); tier "exact" (deterministic, m_low = m) | "lanczos" | "auto"."""
    W1, W2 = np.asarray(W1, np.float64), np.asarray(W2, np.float64)
    gr = weight_grams(W1, W2) if grams is None else grams
    u = math.sqrt(u.size) * u / np.linalg.norm(u)
    if tier == "exact" or (tier == "auto" and u.size <= D_EXACT):
        m = kappa_bound(W1, W2, u, b1, b2, gr)[0]
        return m, m / (1 + 1e-8), 0.0
    ops = [tangent_ops(W1, W2, u, b1, b2)]
    m, lo = m_lanczos(ops, u, k, delta, seed)
    if tier == "auto" and lo > 0.9 and k < 64:                       # sharper rerun, fresh probe, union bound
        return (*m_lanczos(ops, u, 64, delta, seed + 1), 2 * delta)
    return m, lo, delta


def _pt(W1, W2, u, b1, b2, gr):
    """Forward data at a point with radii: (zbar, |y| lower bound, step-rounding radius of Phi(u), da)."""
    f = forward_radii(W1, W2, u, b1, b2, gr)
    rel, d = f["rel_y"], u.size
    ok = rel < 1e-6 and f["da"] < 1e-6
    return f["a"], (f["ny"] * (1 - rel) if ok else 0.0), (3.2 * math.sqrt(d) * rel + 2 * _gam(d + 4) * math.sqrt(d)
                                                           if ok else math.inf), f["da"]


def certify_postnorm(W1, W2, u, b1=None, b2=None, grams=None, tier="auto", delta=DELTA, seed=0, iters=60):
    """p = 1 certificate at ubar = Pi(u) (u = u_{P-1} with Phi recomputed: PART_F6 Algorithm 1).  Returns dict(m, m_low,
    s, L, h, q, r_minus, R, gamma, delta_total, certified, reason, rho_M_bound)."""
    W1, W2 = np.asarray(W1, np.float64), np.asarray(W2, np.float64)
    gr = weight_grams(W1, W2) if grams is None else grams
    d = W1.shape[1]
    ub = math.sqrt(d) * np.asarray(u, np.float64) / np.linalg.norm(u)
    m0, lo, dl = kappa_upper(W1, W2, ub, b1, b2, gr, tier, K_LANCZOS, delta, seed)
    zb, ny, eps, da = _pt(W1, W2, ub, b1, b2, gr)
    s = _up(geodesic(ub, postnorm_step(W1, W2, ub, b1, b2)) + eps)    # >= dist(Pi(u), Phi(Pi(u))) exactly
    out = dict(m=m0, m_low=lo, s=s, L=math.inf, h=math.inf, q=math.inf, r_minus=math.inf, R=math.inf, gamma=math.inf,
               delta_total=dl, certified=False, reason="m>=1", rho_M_bound=math.inf)
    mm, dub = m0 + ETA_M, _gam(d + 4) * math.sqrt(d)
    if lo >= 1:
        out["reason"] = "kappa>=1 (try p>1)"
    R = s / (1 - mm) if mm < 1 and math.isfinite(s) else math.inf
    for _ in range(iters if math.isfinite(R) else 0):
        L = lipschitz_bound(gr, zb, ny, R + dub, d, _nb(b1), _nb(b2), da)
        out.update(L=L, h=_up(2 * L * s / (1 - mm) ** 2), reason="y_lo<=0" if not math.isfinite(L) else "h>=1")
        cert = lyapunov_certificate(mm, s, L) if math.isfinite(L) else None
        if cert is None:
            return out
        rm = _up(cert["r_minus"] * (1 + 8 * U64))
        if rm >= 0.5 * math.pi * math.sqrt(d) * (1 - 1e-12):
            out["reason"] = "cap>quarter circle"
            return out
        if rm <= R:
            q = _up(mm + L * rm)
            ok = m0 + L * dub <= mm and out["h"] < 1 and q < 1
            out.update(r_minus=rm, R=R, q=q, gamma=_up(q * q), certified=bool(ok), rho_M_bound=q,
                       reason="ok" if ok else "h>=1")
            return out
        R = rm * (1 + 1e-12)
    out["reason"] = out["reason"] if not math.isfinite(R) else "no consistent R"
    return out


def certify_pstep(W1, W2, u, p, b1=None, b2=None, grams=None, tier="auto", kp=K_LANCZOS, delta=DELTA, seed=0,
                  iters=60):
    """PART_F6 Thm 3 (v1.1 shared-m0 variant) for Psi = Phi^p at ubar = Pi(u); the chain ubar_j = Phi^j(ubar) is
    recomputed in binary64 with propagated rounding radii.  m0 by kappa_upper (Lanczos k1 = 64), m_p by chain-Gram
    Lanczos (kp).  Returns dict(m0, m_p, s_p, L_p, h, q_p, r_minus, R, rho_ub, normM_ub, supk_ub, delta_total,
    certified, reason)."""
    W1, W2 = np.asarray(W1, np.float64), np.asarray(W2, np.float64)
    gr = weight_grams(W1, W2) if grams is None else grams
    d = W1.shape[1]
    tr = [math.sqrt(d) * np.asarray(u, np.float64) / np.linalg.norm(u)]
    m0, lo, dl = kappa_upper(W1, W2, tr[0], b1, b2, gr, tier, K1_PSTEP, delta, seed)
    pts, err, ag = [], [_gam(d + 4) * math.sqrt(d)], 1.0 + gr["n1"] * gr["n2"]
    for j in range(p):                                                # err[j] >= |computed ubar_j - exact ubar_j|
        pts.append(_pt(W1, W2, tr[-1], b1, b2, gr))
        tr.append(postnorm_step(W1, W2, tr[-1], b1, b2))
        lip = 2 * math.sqrt(d) * ag / pts[-1][1] if pts[-1][1] > 0 else math.inf
        err.append(lip * err[-1] + pts[-1][2])
    e = [_up(geodesic(tr[0], tr[j]) + 1.6 * (err[0] + err[j])) for j in range(p + 1)]
    mp = m_lanczos([tangent_ops(W1, W2, v, b1, b2) for v in tr[:p]], tr[0], kp, delta, seed + 7)[0] + ETA_M
    out = dict(m0=m0, m_p=mp, s_p=e[p], L_p=math.inf, h=math.inf, q_p=math.inf, r_minus=math.inf, R=math.inf,
               rho_ub=math.inf, normM_ub=math.inf, supk_ub=math.inf, delta_total=dl + delta, certified=False,
               reason="m>=1")
    if not (mp < 1 and m0 < math.inf and all(math.isfinite(x) for x in e)):
        return out
    R = max(e[p] / (1 - mp), m0 * e[p] / (1 - mp) + e[1])
    for _ in range(iters):
        Rj, Ls, Lam = R, [], []
        for j in range(p):
            Ls.append(lipschitz_bound(gr, pts[j][0], pts[j][1], Rj + err[j], d, _nb(b1), _nb(b2), pts[j][3]))
            Lam.append(m0 + (lipschitz_bound(gr, pts[0][0], pts[0][1], Rj + e[j] + err[0], d, _nb(b1), _nb(b2),
                                             pts[0][3]) * (Rj + e[j] + err[0]) if j else Ls[0] * (Rj + err[0])))
            Rj *= Lam[-1]
        Lp = _up(sum(Ls[j] * np.prod(Lam[j + 1:]) * np.prod(Lam[:j]) ** 2 for j in range(p)) * (1 + 64 * U64))
        h = _up(2 * Lp * e[p] / (1 - mp) ** 2) if math.isfinite(Lp) else math.inf
        out.update(L_p=Lp, h=h, reason="h>=1" if math.isfinite(Lp) else "y_lo<=0")
        if not h < 1:
            return out
        rm = _up(2 * e[p] / ((1 - mp) * (1 + math.sqrt(1 - h))) * (1 + 8 * U64))
        need = max(rm, Lam[0] * rm + e[1])
        if need >= (1 - mp) * (1 + math.sqrt(1 - h)) / Lp or rm >= 0.5 * math.pi * math.sqrt(d):
            out["reason"] = "no consistent R"
            return out
        if need <= R and Lp * err[0] <= ETA_M:                       # m_p at the exact centre: + ETA_M covers it
            qp, nM = _up(mp + Lp * rm), _up(m0 + Ls[0] * (rm + err[0]))
            out.update(r_minus=rm, R=R, q_p=qp, rho_ub=_up(qp ** (1.0 / p)), normM_ub=nM,
                       supk_ub=max(1.0, nM) ** (p - 1), certified=bool(qp < 1), reason="ok" if qp < 1 else "h>=1")
            return out
        R = need * (1 + 1e-12)
    out["reason"] = "no consistent R"
    return out


def certify(W1, W2, u, p=1, b1=None, b2=None, grams=None, tier="auto", delta=DELTA, seed=0, auto_p=False):
    """Unified entry: p = 1 -> certify_postnorm (u = u_{P-1}), p > 1 -> certify_pstep (u = u_{P-p}).  auto_p: when p = 1
    fails with m_low >= 0.9 or m >= 1, retry p = 4 from the same u (delta_total adds; output gains "p")."""
    gr = weight_grams(W1, W2) if grams is None else grams
    out = certify_postnorm(W1, W2, u, b1, b2, gr, tier, delta, seed) if p == 1 else \
        certify_pstep(W1, W2, u, p, b1, b2, gr, tier, delta=delta, seed=seed)
    out["p"] = p
    if p == 1 and auto_p and not out["certified"] and (out["m_low"] >= 0.9 or out["m"] >= 1):
        o4 = certify_pstep(W1, W2, u, 4, b1, b2, gr, tier, delta=delta, seed=seed)
        o4.update(p=4, delta_total=o4["delta_total"] + out["delta_total"])
        return o4
    return out


def flops(d, r, k=K_LANCZOS, p=4, kp=K_LANCZOS):
    """Leading flop counts (r x d block): weight Grams (once), exact tier per input (2r Gram assembly, Cholesky,
    L^T C L, eigvalsh), Lanczos tier (k JVP + k VJP + reorthogonalisation), p-step extra (2 p kp products), one forward
    step; bytes of the exact-tier workspace (binary64)."""
    n, prod = 2 * r, 4 * d * r + 7 * d
    return dict(grams=6 * d * r * r, exact=n ** 3 / 3 + 2 * n ** 3 + 4 * n ** 3 / 3 + 12 * d * r + 10 * r * r,
                lanczos=2 * k * prod + 2 * k * k * d, pstep=2 * p * kp * prod + 2 * kp * kp * d, fwd=4 * d * r + 3 * d,
                bytes_exact=3 * 8 * n * n)
