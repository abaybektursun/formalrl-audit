"""
B2 steering follow-up: self-correcting Gram segments with plain / centred / Ozaki application, each segment designed
on the CERTIFIED interval left by the previous one, and an a-posteriori Lemma S' certificate (oracle norms of the
actual perturbations; see b2_prec.py and the message for the proof).

Segment (shift mu >= 0, certified input sigma(X) in [ell, tau]):
    Xt = rn(X)                       (E_X = Xt - X; skipped for the input: Xt0 = rn(X0) IS the input)
    A  = mm(Xt, Xt^T)                (engine Gram; F_A = A_stored - Xt Xt^T, incl. normalisation rounding)
    As = (A + mu tau^2 I) / (tau^2 (1+mu))   in binary32
    W  = chain(As) ~ As^{-1/2} in binary32 (mode F) ; Wf = W * s / tau  (s = centring of the last chain residual)
    X+ = mm(Wf, Xt)                          plain
       = w0 Xt + mm(Wf - w0 I, Xt)           centred   (w0 = centre of the certified eigenvalue range of Wf)
       = w0 Xt + mm(hi, Xt) + mm(lo, Xt)     ozaki_centred ((hi, lo) = 2-slice split of Wf - w0 I)
Certificate (Lemma S'):  sigma_i(X+) in g(sigma_i(Xt)) [(1-e)(1-gam) - phi, (1+e)(1+gam) + phi],
    g(x) = s sqrt(1+mu) y / sqrt(y^2+mu), y = x/tau1;  gam = 0.9863 ||F_A|| / (ell1^2 + mu tau1^2);
    phi = ||Delta_W|| / Hmin + ||F_c|| / (g_lo ((1-e)(1-gam)));  Delta_W = (operator actually applied) - s P(As)/tau,
    F_c = binary32 error of the contraction;  e = chain residual on the (Gram-inflated) certified interval.
"""
from __future__ import annotations
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import b2_prec as B  # noqa: E402
from b2_prec import F32, U, rn_1_8_7, mmE  # noqa: E402


def _chain_scalar(stages, s):
    return B.seg_scalar(stages, s)


def segment_certified(X, ell, tau, mu=0.0, how="plain", last=False, mode="F", round_input=True, w_override=None):
    """one segment + its a-posteriori certificate.  Returns (X+, info)."""
    m = X.shape[0]
    X = np.asarray(X, F32)
    Xt = rn_1_8_7(X) if round_input else X
    Xd = Xt.astype(np.float64)
    EX = float(np.linalg.norm(Xd - X.astype(np.float64), 2)) if round_input else 0.0
    ell1, tau1 = max(ell - EX, 0.0), tau + EX
    if ell1 <= 0:
        return None, {"fail": "rounding of the iterate may be singular (ell <= ||E_X||)"}
    A = mmE(Xt, Xt.T)
    As = ((A + F32(mu * tau1 * tau1) * np.eye(m, dtype=F32)) * F32(1.0 / (tau1 * tau1 * (1.0 + mu)))).astype(F32)
    At = Xd @ Xd.T
    FA = float(np.linalg.norm(As.astype(np.float64) * (tau1 * tau1 * (1 + mu)) - mu * tau1 * tau1 * np.eye(m) - At, 2))
    nu = ell1 * ell1 + mu * tau1 * tau1
    if FA > nu / 2:
        return None, {"fail": "Gram error too large for Prop T"}
    gam = 0.9863 * FA / nu
    # chain designed on the certified (rounded) interval; residual evaluated on the Gram-inflated interval
    zlo = (ell1 * ell1 - FA + mu * tau1 * tau1) / (tau1 * tau1 * (1 + mu))
    ztop = (tau1 * tau1 + FA + mu * tau1 * tau1) / (tau1 * tau1 * (1 + mu))
    stages, rc = B.full_chain(math.sqrt(max(zlo, 1e-300)))
    sg = np.geomspace(math.sqrt(zlo), math.sqrt(ztop), 20001)
    gs = _chain_scalar(stages, sg)
    s = 2.0 / (gs.min() + gs.max()) if last else 1.0 / gs.max()
    e = float(np.max(np.abs(s * gs - 1.0)))
    W = B.gram_chain(As, stages, mode)
    Wf = (W.astype(np.float64) * (s / tau1)).astype(F32)
    # exact (binary64) chain on the stored As: the operator the certificate refers to
    Wex = B.gram_chain(As.astype(np.float64), stages, "D") * (s / tau1)
    Hmin = (1.0 / tau1) / math.sqrt(ztop)          # smallest eigenvalue of the ideal As^{-1/2}/tau1 (s is in e)
    Geff = math.sqrt((1 + mu) / ((ell1 / tau1) ** 2 + mu))
    if how == "plain":
        w0 = 0.0
        applied = rn_1_8_7(Wf).astype(np.float64)
        Xp = mmE(Wf, Xt)
        ideal = applied @ Xd
    else:
        w0 = float(F32(0.5 * (1.0 + Geff) * s / tau1)) if w_override is None else w_override
        M = (Wf - F32(w0) * np.eye(m, dtype=F32)).astype(F32)
        if how == "centred":
            Mr = rn_1_8_7(M).astype(np.float64)
            P = mmE(M, Xt)
        else:   # ozaki_centred
            hi, lo = B.ozaki_split_2_1_8_7(M)
            Mr = hi.astype(np.float64) + lo.astype(np.float64)
            P = (mmE(hi, Xt) + mmE(lo, Xt)).astype(F32)
        Xp = (F32(w0) * Xt + P).astype(F32)
        applied = w0 * np.eye(m) + Mr
        ideal = applied @ Xd
    DW = float(np.linalg.norm(applied - Wex, 2))
    Fc = float(np.linalg.norm(Xp.astype(np.float64) - ideal, 2))
    if mu == 0.0:
        glo, ghi = 1.0, 1.0
    else:
        g = lambda x: math.sqrt(1 + mu) * (x / tau1) / math.sqrt((x / tau1) ** 2 + mu)
        glo, ghi = g(ell1), g(tau1)
    base_lo = (1 - e) * (1 - gam)
    phi = DW / Hmin + Fc / (glo * base_lo)
    lo, hi = glo * (base_lo - phi), ghi * ((1 + e) * (1 + gam) + phi)
    # additive (Weyl) alternative for comparison: ||applied - Wex|| ||Xt|| + ||F_c||
    add = DW * tau1 + Fc
    lo_w, hi_w = glo * base_lo - add, ghi * (1 + e) * (1 + gam) + add
    info = dict(EX=EX, FA=FA, gam=gam, e=e, phi=phi, DW=DW, Fc=Fc, Geff=Geff, k=len(stages), w0=w0,
                lo=lo, hi=hi, lo_weyl=lo_w, hi_weyl=hi_w, lo_best=max(lo, lo_w), hi_best=min(hi, hi_w),
                omega_W=DW / (U * max(np.linalg.norm(Wex - w0 * np.eye(m), 2), 1e-300)) if how != "ozaki_centred" else None)
    return Xp, info


def run_scheme(Xt0, ell0, tau0, plan, mode="F"):
    """plan: list of (mu_or_G, how).  mu given via G (G = inf -> mu = 0).  Each segment is designed on the certified
    interval [lo_best, hi_best] of the previous one.  Returns (Q, infos, eps_cert, deltas)."""
    X, ell, tau = np.asarray(Xt0, F32), ell0, tau0
    infos, deltas = [], []
    for i, (G, how) in enumerate(plan):
        mu = 0.0 if not np.isfinite(G) else 1.0 / (G * G)
        Xn, info = segment_certified(X, ell, tau, mu, how, last=(i == len(plan) - 1), mode=mode, round_input=(i > 0))
        if Xn is None or not np.all(np.isfinite(Xn)):
            infos.append(info)
            return None, infos, float("inf"), deltas
        X = Xn
        infos.append(info)
        deltas.append(B.orth_err(X))
        ell, tau = info["lo_best"], info["hi_best"]
        if ell <= 0:
            return X, infos, float("inf"), deltas
    eps = max(tau * tau - 1.0, 1.0 - ell * ell)
    return X, infos, eps, deltas


def rect_count(plan):
    return sum(2 + (1 if how.startswith("ozaki") else 0) for _, how in plan)
