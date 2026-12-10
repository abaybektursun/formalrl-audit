"""F6 deterministic primitives (used by impl/f6_extrapolation_certificate.py): cached weight Grams and certified norms,
forward rounding radii, geodesic distance, the exact 2r-reduction tier for m >= kappa(u) = ||DPhi(u) P_u||_2, and the
Lipschitz bounds L(R) (PART_F6 Thm 1) and L_pre (Thm 1') for Phi(u) = Pi(u + W2 tanh(W1 u + b1) + b2).
Exact tier: G^T G = (d/|y|^2)[P_u + Z C Z^T], Z = [P_u W2, P_u W1^T D (, P_u b2)], C = [[0, I], [I, W2^T W2]] - v v^T,
    v = (tanh(a)/|y|, W2^T yhat (, 1/|y|))   (P_u yhat = P_u W2 tanh(a)/|y| + P_u b2/|y|),
so ||G||^2 <= (d/|y|^2)(1 + max(0, lam_max(C Gam))), Gam = Z^T Z assembled from three CACHED weight Grams (W1 W1^T,
W2^T W2, W1 W2: 6 d r^2 flops once per checkpoint) plus rank-1 terms.  max(0, lam_max(Gam^1/2 C Gam^1/2)) is monotone in
Gam (the ellipsoid Gam^1/2 B grows with Gam), so a Cholesky of Gam + tau I with tau >= every rounding radius of Gam and
of the factorisation, plus explicit radii for L^T C L and eigvalsh (backward error EIG_P n u ||.||_F), gives a rigorous
upper bound; data radii (a, tanh a, |y|) are first order x (1 + 1e-6).  Measured m/kappa - 1 in [1e-12, 2e-9] (dense
SVD, d <= 512; cx5: >= 1 + 1.8e-15 against a 50-digit SVD on 400 adversarial cases, kappa(W) up to 1e10).  The "1 +" is
exact when 2r + 1 < d - 1 (directions outside span Z), so m >= sqrt(d)/|y|: a block whose radial gain c <= 0 is never
certified (inherent for r < (d-1)/2, conservative above).  Per input 29.3 r^3 flops and 6 d^2 bytes at r = d/4.
"""
from __future__ import annotations

import math

import numpy as np

U64 = 2.0 ** -53
EIG_P = 16                                  # eigvalsh backward error model: ||dA|| <= EIG_P n u ||A||_F
C2 = 4.0 / (3.0 * math.sqrt(3.0))           # max |tanh''|
CPI2 = 2.0 / math.sqrt(3.0)                 # ||D^2 Pi(y)|| |y|^2 / sqrt(d) (Lemma 1.1, attained)
Z_STAR = math.atanh(1.0 / math.sqrt(3.0))   # argmax |tanh''|


def _gam(k):
    return k * U64 / (1.0 - k * U64)


def _up(x):
    return float(np.nextafter(float(x), math.inf))


def _nb(x):
    return 0.0 if x is None else float(np.linalg.norm(x))


def _sym_lmax_up(A, abs_err):
    """Rigorous upper bound on lam_max(A_true), |A_true - A|_2 <= abs_err, A computed symmetric."""
    A = (A + A.T) / 2
    if A.shape[0] == 0:
        return 0.0
    return _up(float(np.linalg.eigvalsh(A)[-1]) + abs_err + _gam(EIG_P * A.shape[0]) * float(np.linalg.norm(A)))


def weight_grams(W1, W2):
    """Once per checkpoint: G11 = W1 W1^T, G22 = W2^T W2, G12 = W1 W2, rounding radii, certified n1 >= ||W1||_2,
    n2 >= ||W2||_2, row norms om_i >= |W1[i]| (outward rounded)."""
    W1, W2 = np.asarray(W1, np.float64), np.asarray(W2, np.float64)
    g = _gam(W1.shape[1] + 2)
    f1, f2 = _nb(W1), _nb(W2)
    G11, G22, G12 = W1 @ W1.T, W2.T @ W2, W1 @ W2
    e11, e22, e12 = g * f1 * f1, g * f2 * f2, g * f1 * f2          # || |A||B| ||_F <= ||A||_F ||B||_F
    n1 = min(math.sqrt(max(_sym_lmax_up(G11, e11), 0.0)) * (1 + 4 * U64), f1 * (1 + g))
    n2 = min(math.sqrt(max(_sym_lmax_up(G22, e22), 0.0)) * (1 + 4 * U64), f2 * (1 + g))
    om = np.sqrt(np.sum(W1 * W1, 1)) * (1 + g) + 1e-300
    return dict(G11=G11, G22=G22, G12=G12, e11=e11, e22=e22, e12=e12, n1=_up(n1), n2=_up(n2), om=om,
                rho1=_up(float(np.max(om, initial=0.0))), fro1=f1, fro2=f2)


def block_forward(W1, W2, u, b1=None, b2=None):
    """(a, tanh(a), y = u + W2 tanh(a) + b2) with a = W1 u + b1."""
    a = W1 @ u if b1 is None else W1 @ u + b1
    t = np.tanh(a)
    return a, t, (u + W2 @ t if b2 is None else u + W2 @ t + b2)


def forward_radii(W1, W2, u, b1=None, b2=None, grams=None):
    """Block forward at u (|u| = sqrt d as given) with rounding radii: dict(a, t, y, ny, uu, D, da, rel_y): da bounds
    |a_computed - a| per entry, rel_y bounds |y_computed - y| / |y| + the rounding of |y| (first order); rel_y >= 1 or
    ny = 0 means "no information" (callers fail closed)."""
    gr = weight_grams(W1, W2) if grams is None else grams
    r, d = W1.shape
    a, t, y = block_forward(W1, W2, u, b1, b2)
    with np.errstate(over="ignore"):
        D = 1.0 / np.cosh(a) ** 2                                     # sech^2 (no 1 - tanh^2 cancellation)
    ny, uu = _nb(y), float(u @ u)
    da = _gam(d + 2) * (gr["rho1"] * math.sqrt(uu) + (0.0 if b1 is None else float(np.max(np.abs(b1)))))
    dt = da + 2 * U64                                                 # |tanh'| <= 1
    rel = (_gam(r + 2) * gr["fro2"] * _nb(t) + gr["n2"] * dt * math.sqrt(r) + U64 * (math.sqrt(uu) + _nb(b2))) \
        / ny + _gam(d + 2) if ny > 0 else math.inf
    return dict(a=a, t=t, y=y, ny=ny, uu=uu, D=D, da=da, dt=dt, rel_y=rel)


def postnorm_step(W1, W2, u, b1=None, b2=None):
    y = block_forward(W1, W2, u, b1, b2)[2]
    return math.sqrt(u.size) * y / np.linalg.norm(y)


def geodesic(u, v):
    """Geodesic distance on the sphere of radius sqrt(d) through the directions of u, v (outward rounded, including
    the rounding of the two unit vectors and of |a - b|)."""
    a, b = u / np.linalg.norm(u), v / np.linalg.norm(v)
    th = 2.0 * math.atan2(_nb(a - b), _nb(a + b))
    return _up(math.sqrt(u.size) * (th * (1 + _gam(2 * u.size + 8)) + 4 * _gam(u.size + 4)))


def kappa_bound(W1, W2, u, b1=None, b2=None, grams=None):
    """Tier "exact": certified m >= kappa(Pi(u)) (deterministic).  Returns (m, rel_y, da): rel_y bounds the relative
    error of the computed |y|, da the absolute error of each computed a_i (first-order radii x (1 + 1e-6)).
    Fails closed (m = inf) when rel_y or da >= 1e-6 (the first-order radii carry a 1e-6 cushion) or the Cholesky
    enclosure fails; in particular never a negative or finite m for an unresolved |y| (cx5's rel_y >= 1 case)."""
    W1, W2 = np.asarray(W1, np.float64), np.asarray(W2, np.float64)
    gr = weight_grams(W1, W2) if grams is None else grams
    r, d = W1.shape
    u = math.sqrt(d) * u / np.linalg.norm(u)
    f = forward_radii(W1, W2, u, b1, b2, gr)
    a, t, y, D, ny, uu, da, dt, rel_y = (f[k] for k in ("a", "t", "y", "D", "ny", "uu", "da", "dt", "rel_y"))
    if not (rel_y < 1e-6 and da < 1e-6):
        return math.inf, rel_y, da
    nb2, nt, dD = _nb(b2), _nb(t), 2 * da + 4 * U64                  # |d log sech^2 / da| <= 2
    al, w, w2u, w1u = t / ny, W2.T @ (y / ny), W2.T @ u, W1 @ u
    nal, nw = _nb(al), _nb(w)
    dal, dw = (dt * math.sqrt(r) + nt * rel_y) / ny, gr["n2"] * 2 * rel_y + _gam(d + 2) * gr["fro2"]
    G12 = (gr["G12"].T - np.outer(w2u, w1u) / uu) * D[None, :]       # (P_u W2)^T (P_u W1^T D)
    G22 = D[:, None] * (gr["G11"] - np.outer(w1u, w1u) / uu) * D[None, :]
    I = np.eye(r)
    Gam = np.block([[gr["G22"] - np.outer(w2u, w2u) / uu, G12], [G12.T, G22]])
    C, v = np.block([[0 * I, I], [I, gr["G22"]]]), np.r_[al, w]
    if b2 is not None:                                                # a = Z1 al + Z2 w + z3/|y|, z3 = P_u b2
        z3 = b2 - u * (u @ b2) / uu
        g3 = np.r_[W2.T @ z3, D * (W1 @ z3)]
        Gam = np.block([[Gam, g3[:, None]], [g3[None, :], np.array([[z3 @ z3]])]])
        C, v = np.pad(C, ((0, 1), (0, 1))), np.r_[v, 1.0 / ny]
    C = C - np.outer(v, v)
    n, g = Gam.shape[0], _gam(Gam.shape[0] + 1)
    eG = (2 * gr["e22"] + 2 * gr["e12"] + gr["e11"] + 2 * dD * _nb(G12) + 3 * dD * _nb(G22) + dD * nb2 * gr["fro1"]
          + _gam(d + 8) * (gr["fro1"] + gr["fro2"] + nb2) ** 2) * (1 + 1e-6)
    eC = (2 * nal * dal + U64 * nal ** 2 + 2 * (dal * nw + nal * dw + U64 * (nal * nw + math.sqrt(r))) + gr["e22"]
          + 2 * nw * dw + U64 * (_nb(gr["G22"]) + nw ** 2) + 3 * (nal + nw + 1) * rel_y / ny) * (1 + 1e-6)
    tau = 1.01 * (eG + g * float(np.trace(Gam))) / (1 - n * g) + 1e-300
    for _ in range(80):                                               # L L^T >= Gam_true: monotone in Gam
        try:
            Lc = np.linalg.cholesky(Gam + tau * np.eye(n))
            break
        except np.linalg.LinAlgError:
            tau *= 4.0
    else:
        return math.inf, rel_y, da
    lf2 = _nb(Lc) ** 2
    lam = _sym_lmax_up(Lc.T @ (C @ Lc), _gam(2 * n + 4) * lf2 * _nb(C) + lf2 * eC)
    return _up(math.sqrt(d) / (ny * (1 - rel_y)) * math.sqrt(1.0 + max(0.0, lam)) * (1 + 8 * U64)), rel_y, da


def tau_sup(z, rad):
    """sup{|tanh''(x)| : |x - z_i| <= rad_i} (even, unimodal on [0, inf), peak at Z_STAR)."""
    lo, hi = z - rad, z + rad
    hit = ((lo <= Z_STAR) & (Z_STAR <= hi)) | ((lo <= -Z_STAR) & (-Z_STAR <= hi))
    with np.errstate(over="ignore"):
        t2 = np.maximum(*(np.abs(2.0 * np.tanh(x) / np.cosh(x) ** 2) for x in (lo, hi)))
    return np.where(hit, C2, t2 * (1 + 16 * U64) + 1e-300)


def lipschitz_bound(gr, zbar, ny_lo, R, d, nb1=0.0, nb2=0.0, da=0.0):
    """L(R) of PART_F6 Thm 1 (ny_lo a LOWER bound on |ybar|, zbar = W1 ubar + b1 with abs. error da); inf if Y <= 0."""
    a = 1.0 + gr["n1"] * gr["n2"]
    Y = ny_lo - a * R
    if not Y > 0:
        return math.inf
    T = float(np.max(gr["om"] * tau_sup(np.asarray(zbar), gr["om"] * R + da), initial=0.0))
    erad, sd = gr["n2"] * (math.sqrt(len(gr["om"])) + nb1) + nb2, math.sqrt(d)
    return _up((sd * gr["n1"] * gr["n2"] * T / Y + CPI2 * sd * a * a / (Y * Y) + erad / (sd * Y)) * (1 + 32 * U64))


def lipschitz_prenorm(gr, rho_lo, d):
    """PART_F6 Thm 1': ||DG(x) - DG(x')|| <= L_pre |x - x'| for G(x) = x + f(Pi x) on |x| >= rho_lo sqrt d."""
    return _up(gr["n1"] * gr["n2"] * (C2 * gr["rho1"] + CPI2 / math.sqrt(d)) / rho_lo ** 2 * (1 + 16 * U64))
