"""Gram-space segmented polar factor: Q ~ Polar(X) with 2 rectangular (m x m x n) engine GEMMs per segment (THM-B2).

Drop-in. A segment works on the m x m Gram only:
    Xt = rn(X);  A = Xt Xt^T (engine, tiled);  As = (A + mu tau^2 I) / (tau^2 (1 + mu))         [shift mu >= 0]
    W  = prod_t q_t(A_t),  q_t(a) = c1 + c3 a,  A_{t+1} = q_t(A_t)^2 A_t   (closed-form optimal cubics, binary32 m x m)
    X+ = w0 Xt + mm(W' - w0 I, Xt)            (centred contraction; 'oza': W' - w0 I split into two (1,8,7) slices)
with W' = W / tau ~ sqrt(1+mu)(A + mu tau^2)^-1/2 and w0 the centre of W's certified spectrum.
Why (THM-B2): the final contraction of ANY Gram scheme costs Theta(u kappa) when it rounds W ~ A^-1/2 (proved
lower bound 0.84 u kappa, upper 2 w_W u kappa), so one segment cannot go beyond kappa ~ 15 at 0.05. A Tikhonov shift
mu = 1/G^2 caps ||W|| at G (G* ~ 212 / omega per segment) and centring makes the error scale with ||W - w0 I||; later
segments repair earlier ones (self-correction), so the final error is ~ omega u (1/r_{S-1} - 1) + chain residual.
The m x m work MUST be binary32: in (1,8,7) the Gram eigenvalues kappa^-2 drown (no Gram method works beyond
kappa ~ 3.7 at 0.05 with engine m x m arithmetic, THM-B2 G2).

    Q, info = gram_polar(X, kappa, scheme="T2-cen" | "T2-oza" | "T3-cen")
    Q, info = polar_dispatch(X, kappa, eps=1e-2)    # cheapest of {Gram schemes, B1 rectangular chain} meeting eps
Guards (copy-paste): HORIZON_LOG2[scheme][eps] (conservative model of THM-B2, N = 32768 column); a Gram scheme is
used only if it beats the rectangular chain in FLOPs (n/m above its crossover) and, with safe=True, only if X is
already (1,8,7)-exact or 2 sqrt(m) kappa / 257 <= 1 (the first rounding rn(X) cannot erase sigma_min; kill B2-K3),
else the B1 chain (safe mode). Segment rounding is MULTIPLICATIVE, X+ = (I + E_c W'^-1) W' Xt with
||E_c W'^-1|| <= omega u (Geff - 1)/2, so small singular values are not swamped (THM-B2 Lemma S').
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b1_noise_penalised_minimax_chains as B1  # noqa: E402
import b5_certified_spectral_brackets as B5  # noqa: E402  (accumulator index h_acc, THM-B9)

F32 = np.float32
U187 = 2.0 ** -8
G_STAR = 212.0                       # per-segment optimal shift cap 0.83/(omega u), omega = 1
# e4m3 contractions (THM-B11 Prop G): phi = omega u8 (Geff - 1)/2 -> G* = 0.83/(omega u8) = 13.3, gain/segment 88 -> 5.5,
# so an fp8 schedule needs >= 2.6x the segments: 1.31x the bf16 time even at 2x fp8 throughput. REFUSED: keep "bf16".
G_STAR_FP8, OPERAND_FMT = 0.83 * 16.0, "bf16"
OMEGA = 1.0                          # spectral rounding constant ||rn(M) - M|| <= OMEGA u ||M|| (measured 0.13-0.69)
EPS_CHAIN = 1e-7
SCHEMES = {"T2-cen": ("cen", "cen"), "T2-oza": ("cen", "oza"), "T3-cen": ("cen", "cen", "cen")}
HORIZON_LOG2 = {"T2-cen": {0.05: 9.75, 1e-2: 7.75, 2 ** -8: 7.0},
                "T2-oza": {0.05: 12.25, 1e-2: 11.25, 2 ** -8: 10.5},
                "T3-cen": {0.05: 13.75, 1e-2: 13.0, 2 ** -8: 12.5}}
# Accumulator model (THM-B9). "rn" and promoted tensor-core tiles "tc_<ARCH>" keep HORIZON_LOG2 (measured Gram error
# <= 12 u32 < model f = 0.5 u32 sqrt(n)).  A whole-K MMA chain "tc_<ARCH>_chain" (the safe default, see impl/b5) has a
# one-signed Gram truncation bias (measured 0.04-0.12 n u32, adversarial 0.45 n u32; kill B9-K2: A100 chain drops
# lambda_min to 0 at kappa = 34) -> Gram schemes only if kappa^2 (0.5 sqrt(n) + 0.22 n) u32 <= CHAIN_GRAM_BUDGET (model)
# and, with safe=True, gam(h_acc(n)) m kappa^2 <= 1/8 (PROVEN rank retention: Weyl, ||F_A|| <= gam ||Xt||_F^2).
ACC_MODEL = "tc_A100_chain"
CHAIN_GRAM_BUDGET = 0.02


def cubic_chain(rho, eps=EPS_CHAIN, max_stages=60):
    """Greedy optimal odd cubics for sigma in [rho, 1] (top anchored at 1); returns ([(c1, c3)], final ratio)."""
    st = []
    while (1 - rho) / (1 + rho) > eps and len(st) < max_stages:
        c1, c3, lo, top = B1.cubic_stage(rho)
        st.append((c1 / top, c3 / top))
        rho = lo / top
    return st, rho


def gram_chain(A, stages, fp64=False):
    """W = prod q_t(A_t) (A symmetric, m x m) in binary32 (or binary64), R1 recursion with symmetrisation."""
    dt = np.float64 if fp64 else F32
    A = np.asarray(A, dtype=dt)
    I = np.eye(A.shape[0], dtype=dt)
    W = None
    for t, (c1, c3) in enumerate(stages):
        q = (dt(c1) * I + dt(c3) * A).astype(dt)
        W = q if W is None else np.matmul(q, W, dtype=dt)
        if t < len(stages) - 1:
            A = np.matmul(q, np.matmul(A, q, dtype=dt), dtype=dt)
            A = ((A + A.T) * dt(0.5)).astype(dt)
    return W if W is not None else I


def _split2(M):
    hi = B1.rn_1_8_7(M)
    return hi, B1.rn_1_8_7((M - hi).astype(F32))


def _segment(X, r, tau, mu, how, last, fp64):
    """One segment for sigma(X) in [r tau, tau]; returns X+ and the model interval (lo, hi) of its singular values."""
    if fp64:
        Xt = np.asarray(X, dtype=np.float64)
        A = B1.mm(Xt, Xt.T, engine=False)
    else:
        Xt = B1.rn_1_8_7(X)
        A = B1.mm(Xt, Xt.T)
    m = A.shape[0]
    dt = np.float64 if fp64 else F32
    As = ((A + dt(mu * tau * tau) * np.eye(m, dtype=dt)) * dt(1.0 / (tau * tau * (1.0 + mu)))).astype(dt)
    rs = math.sqrt((r * r + mu) / (1.0 + mu))
    stages, rc = cubic_chain(0.9 * rs if not fp64 else rs * (1 - 1e-9), 1e-15 if fp64 else EPS_CHAIN)
    W = gram_chain(As, stages, fp64).astype(np.float64)
    geff = 1.0 / rs                                   # W' spectrum ~ [1, Geff] * scale  (y / sqrt(y^2 + mu) map)
    scale = 1.0 / tau * (2.0 / (1.0 + rc) if last else 1.0)
    W = W * scale
    w0 = 0.5 * (1.0 + geff) * scale
    M = W - w0 * np.eye(m)
    if fp64:
        Xn = w0 * Xt + B1.mm(M, Xt, engine=False)
    elif how == "oza":
        hi, lo = _split2(M.astype(F32))
        Xn = (F32(w0) * Xt + B1.mm(hi, Xt) + B1.mm(lo, Xt)).astype(F32)
    else:
        Xn = (F32(w0) * Xt + B1.mm(M.astype(F32), Xt)).astype(F32)
    e = (1.0 - rc) / (1.0 + rc)
    phi = 0.0 if fp64 else OMEGA * (U187 ** 2 if how == "oza" else U187) * (geff - 1.0) / 2.0   # ||E_c W'^-1||
    g_r = r * math.sqrt((1.0 + mu) / (r * r + mu))
    return Xn, (g_r * (1.0 - e) * (1.0 - phi), (1.0 + e) * (1.0 + phi))


def gram_polar(X, kappa, scheme="T2-cen", fp64=False, nu=None):
    """Polar factor of X (m x n, m <= n) with sigma_1/sigma_min <= kappa, via the segment schedule `scheme`."""
    X = np.asarray(X)
    if X.shape[0] > X.shape[1]:
        Q, info = gram_polar(X.T, kappa, scheme, fp64, nu)
        return Q.T, info
    m, n = X.shape
    nu = B1.frobenius_upper(X) if nu is None else float(nu)
    l0 = B1.power_lower(X)
    Y = (np.asarray(X, dtype=np.float64) / nu).astype(np.float64 if fp64 else F32)
    r, tau = l0 / (float(kappa) * nu), 1.0            # nu >= sigma_1: top of the certified interval is 1
    hows = SCHEMES[scheme]
    for i, how in enumerate(hows):
        last = i == len(hows) - 1
        mu = 0.0 if last else 1.0 / (G_STAR * G_STAR)
        Y, (lo, hi) = _segment(Y, r, tau, mu, how, last, fp64)
        tau = hi * (1.0 + (0.0 if fp64 else 2 * U187))   # model top (multiplicative rounding phi, chain residual e)
        r = lo / tau
    rect = sum(3 if h == "oza" else 2 for h in hows)
    return Y, {"scheme": scheme, "rect_gemms": rect, "nu": nu}


def scheme_cost(m, n, kappa, scheme):
    """FLOPs (2pqr): rectangular products 2m^2 n each; binary32 m x m squares 2m^3 each (3 per cubic stage - 2)."""
    hows = SCHEMES[scheme]
    r, total = 1.0 / kappa, 0
    for i, how in enumerate(hows):
        last = i == len(hows) - 1
        mu = 0.0 if last else 1.0 / (G_STAR * G_STAR)
        rs = math.sqrt((r * r + mu) / (1.0 + mu))
        k = len(cubic_chain(0.9 * rs)[0])
        total += (3 if how == "oza" else 2) * 2 * m * m * n + max(3 * k - 2, 0) * 2 * m ** 3
        geff = 1.0 / rs
        phi = OMEGA * (U187 ** 2 if how == "oza" else U187) * (geff - 1.0) / 2.0
        r = r * math.sqrt((1.0 + mu) / (r * r + mu)) * (1.0 - phi) / (1.0 + phi)
    return total


def rect_cost(m, n, kappa, safe=True):
    pre, stages, _ = B1.select_chain(1.0 / (kappa * math.sqrt(m)), m, safe)   # Frobenius-scaled design floor
    return (len(pre) + len(stages)) * (4 * m * m * n + 2 * m ** 3)


def polar_dispatch(X, kappa, eps=1e-2, safe=True):
    """Cheapest scheme whose horizon covers (kappa, eps); never more FLOPs than the B1 rectangular chain."""
    X = np.asarray(X)
    m, n = min(X.shape), max(X.shape)
    best, best_cost = "rect", rect_cost(m, n, kappa, safe)
    eps_key = max(k for k in (0.05, 1e-2, 2 ** -8) if k <= eps) if eps >= 2 ** -8 else None
    exact = bool(np.array_equal(B1.rn_1_8_7(X), np.asarray(X, dtype=F32)))    # rn(X) == X: no rank-dropping first rounding
    gram_ok = eps_key is not None and (not safe or exact or 2.0 * math.sqrt(m) * kappa / 257.0 <= 1.0)
    if ACC_MODEL.endswith("_chain"):                        # one-signed Gram bias would swamp lambda_min ~ 1/kappa^2
        gram_ok = gram_ok and kappa * kappa * (0.5 * math.sqrt(n) + 0.22 * n) * 2.0 ** -24 <= CHAIN_GRAM_BUDGET
        gram_ok = gram_ok and (not safe or B5.gam(B5.h_acc(n, ACC_MODEL)) * m * kappa * kappa <= 0.125)
    for sch in SCHEMES if gram_ok else ():
        if math.log2(kappa) <= HORIZON_LOG2[sch][eps_key]:
            c = scheme_cost(m, n, kappa, sch)
            if c < best_cost:
                best, best_cost = sch, c
    if best == "rect":
        Q, info = B1.polar_187(X, kappa=kappa, safe=safe)
    else:
        Q, info = gram_polar(X, kappa, best)
    info.update({"dispatch": best, "flops": best_cost, "rect_flops": rect_cost(m, n, kappa, safe)})
    return Q, info
