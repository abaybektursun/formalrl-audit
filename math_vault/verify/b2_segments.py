"""
B2 segmented Gram scheme (coordinator's candidate), minimax / m x m side.

Segment 1 (conditioning):  A_0 = mm(X_0, X_0^T)   [engine rect #1]
                           W_1 = w_1(A_0)          [m x m, binary32, representation R2]
                           X_1 = mm(W_1, X_0)      [engine rect #2]      spread s_1 ~ eps_1 + omega u kappa
Segment k >= 2 (polishing, centred):
                           X~ = rn(X_{k-1});  A = mm(X~, X~^T) [engine rect];  R = A - I (binary32)
                           E = W_k - I  accumulated in the CENTRED state (E, R)  [m x m, engine or binary32]
                           X_k = X~ + mm(E, X~)    [engine rect]         spread s_k ~ omega u (s_{k-1} + omega u)

Centred recursion "R1c" (state E_t = W_t - I, R_t = A_t - I, all small):
    K   = H_t - I = (g0 - 1) I + R (g1 I + g2 R + ...)        g = Taylor coefficients of h_t at 1
    E  <- K + E + K E                                         (W_{t+1} = (I + K)(I + E))
    J   = 2K + K^2;   R <- R + J + J R                        (A_{t+1} = (I + K)^2 (I + R), commuting)
Square products per stage: (q - 1) + [t > 0] + 2 [t < T-1]  -- identical to R1/R2.
Chains are in the CENTRED gauge: stage t maps [1 - e_{t-1}, 1 + e_{t-1}] onto [1 - e_t, 1 + e_t]
(gauge freedom, THM-B1 Thm 1(3)), so every intermediate A_t has spectrum around 1.
"""
from __future__ import annotations
import math
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from float_formats import rn_1_8_7, matmul_1_8_7_acc32 as mmE  # noqa: E402
from b1_chainlib import remez_odd_f64  # noqa: E402
import b2_gram as G  # noqa: E402

F32 = np.float32
u = 2.0 ** -8


def centred_gauge_chain(e0, degs):
    """Greedy chain from [1 - e0, 1 + e0], every stage output centred at 1. Returns (coeffs, e_list)."""
    chain, es, e = [], [e0], e0
    for d in degs:
        rho = (1 - e) / (1 + e)
        if rho >= 1 - 1e-15:
            c, E = np.r_[1.0, np.zeros((d - 1) // 2)], 0.0
        else:
            c, E, _ = remez_odd_f64(rho, d)
        tau = 1.0 + e
        k = np.arange(len(c))
        chain.append(np.asarray(c, dtype=np.float64) / tau ** (2 * k + 1))
        e = float(E)
        es.append(e)
    return chain, es


def polish_stages(e0, eps, d=5, Tmax=20):
    for T in range(1, Tmax + 1):
        ch, es = centred_gauge_chain(e0, [d] * T)
        if es[-1] <= eps:
            return T, ch, es
    raise RuntimeError


def _ctx(prec):
    if prec == "E":
        return mmE
    return lambda a, b: np.matmul(a.astype(F32), b.astype(F32), dtype=F32)


def centred_R1c(R0, chain, prec="F"):
    """E = W - I for the centred chain applied to A = I + R0 (R0 binary32). Engine-safe: all operands small."""
    mm = _ctx(prec)
    m = R0.shape[0]
    I = np.eye(m, dtype=F32)
    R = R0.astype(F32)
    E = None
    T = len(chain)
    for t, c in enumerate(chain):
        g = G.centred(c, 1.0)
        q = len(g) - 1
        if q == 0:
            K = F32(g[0] - 1.0) * I
        else:
            inner = F32(g[q]) * I if q == 1 else None
            if q >= 2:
                inner = F32(g[q]) * R + F32(g[q - 1]) * I
                for kk in range(q - 2, 0, -1):
                    inner = mm(R, inner) + F32(g[kk]) * I
            K = (F32(g[0] - 1.0) * I + mm(R, inner)).astype(F32) if q >= 2 else (F32(g[0] - 1.0) * I + F32(g[1]) * R)
        E = K if E is None else (K + E + mm(K, E)).astype(F32)
        if t < T - 1:
            J = (F32(2.0) * K + mm(K, K)).astype(F32)
            R = (R + J + mm(J, R)).astype(F32)
            R = (R + R.T) * F32(0.5)
    return E


def centred_squares(degs):
    """K: (q-1) products (q >= 2; 0 for the cubic), E update 1 (t > 0), A update 2 (J = 2K + K^2, J R)."""
    T = len(degs)
    return sum(max((d - 1) // 2 - 1, 0) + (1 if t > 0 else 0) + (2 if t < T - 1 else 0) for t, d in enumerate(degs))


def segment1(X0, kappa, eps1, degs=None):
    """Gram conditioning segment. W_1 in binary32 (R2). Returns X_1 (binary32) and squares used."""
    if degs is None:
        T, ch, rh, E = G.stages_needed(1.0 / kappa, eps1, 5)
        degs = [5] * T
    else:
        ch, rh, E = G.greedy_chain(1.0 / kappa, degs)
    A0 = mmE(X0, X0.T).astype(np.float64)
    W = G.gram_R2(A0, ch, "F")
    X1 = mmE(W.astype(F32), X0)
    return X1, G.gram_squares(degs), E


def segment_polish(Xk, s_in, eps_chain, prec_mm="F", d=5, degs=None):
    """Centred polishing segment on rn(X_k) with certified input spread s_in."""
    if degs is None:
        T, ch, es = polish_stages(s_in, eps_chain, d)
        degs = [d] * T
    else:
        ch, es = centred_gauge_chain(s_in, degs)
    Xt = rn_1_8_7(Xk.astype(F32))
    A = mmE(Xt, Xt.T)
    R = A - np.eye(A.shape[0], dtype=F32)
    Em = centred_R1c(R, ch, prec_mm)
    Xn = (Xt + mmE(Em, Xt)).astype(F32)
    return Xn, centred_squares(degs), es[-1]


def spread(X):
    X = np.asarray(X, dtype=np.float64)
    if not np.all(np.isfinite(X)) or np.abs(X).max() > 1e6:
        return math.inf
    s = np.linalg.svd(X, compute_uv=False)
    return float(max(abs(s.max() - 1), abs(1 - s.min())))


def best_polish(s_in, eps, degset=(3, 5, 7, 9), Tmax=3):
    """Exhaustive min-squares centred polishing chain from spread s_in to eps (ties: fewer stages, lower degree)."""
    import itertools
    best = (math.inf, None, None)
    for L in range(1, Tmax + 1):
        for degs in itertools.product(degset, repeat=L):
            sq = centred_squares(degs)
            if sq > best[0]:
                continue
            ch, es = centred_gauge_chain(s_in, list(degs))
            if es[-1] <= eps and (sq, L, sum(degs)) < (best[0], len(best[1]) if best[1] else 99, sum(best[1]) if best[1] else 999):
                best = (sq, degs, es[-1])
    return best
