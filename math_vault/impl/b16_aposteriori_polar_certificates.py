"""A-posteriori rigorous orthogonality certificates for the (1,8,7) / fp8 polar chain of impl/b1 (THM-B16).

Drop-in, opt-in (impl/b1.polar_187 untouched; same chain, same bits; exact 2^-k prescale if max|G| not in [2^-24, 2^24]):

    Q, info = polar_187_certified(G, kappa=100.0)        # same arguments as impl/b1.polar_187
    info["eps_rigorous"]    # PROVEN, deterministic: max_i |sigma_i(Q) - 1| <= eps_rigorous (None = no certificate)
    info["eps_randomized"]  # randomized=True: PROVEN except w.p. ALPHA^-PROBES over fresh internal probes (seed=None)
    info["eps_model"]       # impl/b1's calibrated value (comparison only; never used as a certificate)
    Xp, sb = certify_stage(X, stage, fp8=False)           # one S_R stage + its a-posteriori bound dict

Deterministic certificate (THM-B16 Thm 1). Only the LAST engine stage is needed: with X~ = q(X_{T-1}) and the engine's own
R^ = mm(X~, X~^T) - c0 I and R2^ = mm(R^, R^), sigma(X~)^2 is enclosed in c0 +- r_d, r_d = ||R^||_ub + phi_F, where
||R^||_ub is a Schatten-4 bound read off R2^ (free) and phi_F = gam_A rho(|X~||X~|^T) + ... bounds the Gram accumulation
error (Lemma T, impl/b1 ACC_MODEL; Collatz-Wielandt, rounding divided out, outward); then sigma(Q) is in |p|([L, U]) +- post
with Lemma R's chain re-run on the computed matrices (exact operand differences instead of omega, CW instead of alpha).
Nothing about earlier stages, the binary32 prefix, fp8 middle stages or the caller's kappa enters. Its floor is
|g1| gam_A rho(|X~||X~|^T) ~ gam_A m / pi (dense iterates): the exact sup of ||F|| over the Lemma-T model, not looseness.
Randomized certificate (THM-B16 Thm 2, Halko-Martinsson-Tropp Lemma 4.1 on E^(2q+1), E = Q Q^T - I): model-free (no
accumulator or rounding model of the engine; binary64 matvec rounding is bounded rigorously), PROBES Gaussian probes.
Side cost: last stage only, 2 CW_ITERS binary32 passes over |X~| + ~10 O(m^2) passes (+ 2 (2 POWER + 1) binary64 probe
passes over Q if randomized); no branch inside any tiled GEMM loop (impl/b1.mm's loop nest is never touched).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b1_noise_penalised_minimax_chains as B1  # noqa: E402
from b5_certified_spectral_brackets import _dn, _up, eta_acc, gam, h_acc  # noqa: E402

F32, U32, U64 = np.float32, 2.0 ** -24, 2.0 ** -53
CW_ITERS = 2                 # Collatz-Wielandt sweeps from x = 1 (measured: within 5e-5 of rho on dense iterates)
OUT = 1.0 + 2.0 ** -40       # outward factor for every composite binary64 scalar bound (covers < 8000 roundings)
GRID = 16385                 # polynomial-range grid on [L, U] (slack P2 h^2 / 8: < 3e-12 for U - L <= 0.02)
PROBES, POWER, ALPHA = 12, 1, 10.0   # randomized certificate: failure probability ALPHA^-PROBES = 1e-12
EPS_TARGET = 2.0 ** -8       # certified iff eps <= target (an orthogonality bound looser than (1,8,7) storage is useless)
ETA_ELEM = 2.0 ** -100       # >= spectral norm of all binary32 elementwise underflow terms (2^-149 per entry)


def _absnorm2(A, iters=CW_ITERS):
    """Rigorous upper bound on || |A| ||_2^2 = rho(|A||A|^T) for binary32 A: Collatz-Wielandt rho(W) <= max_i (Wx)_i/x_i
    (W >= 0, any x > 0) with binary32 matvecs; their rounding is divided out (gamma(u32), nonnegative sums) and product
    underflow (<= 2^-126 each, FTZ-safe) is added as an absolute slack (x >= 2^-40)."""
    a = np.abs(np.asarray(A))
    assert a.dtype == F32, "binary32 input (the engine's matrices)"
    m, n = a.shape
    amax = float(a.max()) if a.size else 0.0
    if amax == 0.0:
        return 0.0
    corr, sl = 1.0 / _dn((1 - gam(m + 2)) * (1 - gam(n + 2)) * (1 - 2 * U32)), (n + m * n * amax) * 2.0 ** -86
    x, best = np.ones(m, F32), math.inf
    for _ in range(iters):
        y = a @ (a.T @ x)
        mx = float(y.max())
        best = min(best, _up((float(np.max(y / x)) + sl) * corr))
        if mx <= 0.0:
            break
        x = np.maximum(y / F32(mx), F32(2.0 ** -40))
    return best


def _specub(A):
    """Rigorous upper bound on ||A||_F >= ||A||_2 (binary64 accumulation of the exactly converted entries)."""
    v = np.asarray(A, dtype=np.float64).ravel()
    return _up(math.sqrt(_up((float(np.dot(v, v)) + v.size * 5e-324) / _dn(1.0 - gam(v.size + 1, U64))))) if v.size else 0.0


def _prange(g0, g1, g2, c0, L, U):
    """Rigorous (min, max) of p(x) = x h(x^2 - c0), h(z) = g0 + g1 z + g2 z^2, on [L, U] (grid + interpolation slack)."""
    x = np.linspace(L, U, GRID)
    x[0], x[-1] = L, U
    w = x * x + c0
    z = x * x - c0
    p = x * (g0 + z * (g1 + g2 * z))
    err = 32.0 * U64 * float(np.max(x * (abs(g0) + abs(g1) * w + 3.0 * abs(g2) * w * w)))
    zm = max(abs(L * L - c0), abs(U * U - c0))
    p2 = (6.0 * U * (abs(g1) + 2.0 * abs(g2) * zm) + 8.0 * U ** 3 * abs(g2)) * 1.001        # >= sup |p''|
    hgap = float(np.max(np.diff(x))) * 1.001 if GRID > 1 else 0.0
    s = _up(p2 * hgap * hgap / 8.0 + err) * OUT
    return _dn(float(p.min()) - s), _up(float(p.max()) + s)


def _models(fp8, acc, acc8):
    acc = B1.ACC_MODEL if acc is None else acc
    return acc, ((B1.FP8_ACC if acc8 is None else acc8) if fp8 else acc)


def certify_stage(X, stage, fp8=False, acc=None, acc8=None, interval=None):
    """Run one S_R stage exactly as impl/b1.stage_sr (bit-identical) and certify it a posteriori.
    interval = (lo, hi) with sigma(X) in [lo, hi] (optional premise; adds the Weyl-propagated enclosure of sigma(X~)).
    Returns (X+, dict): 'L', 'U' (sigma(X~) enclosure), 'lo', 'hi' (sigma(X+) enclosure), 'post' (>= ||X+ - p(X~)||),
    the runtime replacements of R8's worst-case constants and the individual terms."""
    g0, g1, g2, c0 = (float(F32(v)) for v in stage)          # the binary32 parameters the engine really uses
    q = B1.q8 if fp8 else B1.rn_1_8_7
    Xt = q(X)                                                 # ---- engine stage, identical to impl/b1.stage_sr
    R = B1.mm(Xt, Xt.T)
    R[np.diag_indices_from(R)] -= F32(c0)
    R2 = B1.mm(R, R)
    M = F32(g1) * R + F32(g2) * R2
    Mq = q(M)
    Xp = (F32(g0) * Xt + B1.mm(Mq, Xt)).astype(F32)
    m, n = Xt.shape                                           # ---- binary64 side computation (Lemma R, a posteriori)
    accR, accA = _models(fp8, acc, acc8)
    gA, gR, gC = gam(h_acc(n, accA)), gam(h_acc(m, accR)), gam(h_acc(m, accA))
    eA, eR = eta_acc(accA), eta_acc(accR)
    # mm re-rounds its operands: rn is idempotent, so mm sees Xt and Mq themselves; e4m3 values are checked explicitly
    lattice_ok = not fp8 or (bool(np.array_equal(B1.rn_1_8_7(Xt), Xt)) and bool(np.array_equal(B1.rn_1_8_7(Mq), Mq)))
    Rq = B1.rn_1_8_7(R)                                       # differences below are exact in binary32 (Sterbenz)
    rhoA = _absnorm2(Xt)                                      # >= rho(|X~||X~|^T)      (R8: alpha_a2 u'^2)
    phiF = _up((gA * rhoA + 2 * m * n * eA + U32 / (1 - U32) * float(np.max(np.abs(np.diagonal(R))))) * OUT)
    dR, fR, fRq, fR2, fM, dM = (_specub(a) for a in (Rq - R, R, Rq, R2, M, Mq - M))  # Frobenius; d_* >= ||q(.) - .||
    rhoR2 = _absnorm2(Rq)                                     # >= || |R~| ||^2          (R8: alpha_r2 ||R~||^2)
    G2F = _up((gR * math.sqrt(rhoR2) * fRq + 2 * m * m * eR) * OUT)     # >= ||R2^ - R~^2||_F
    G2 = _up((gR * rhoR2 + 2 * m * m * eR) * OUT)                       # >= ||R2^ - R~^2||_2
    d2 = np.diagonal(R2).astype(np.float64)                  # ||K||_F^2 = (||R~||_F^2 - tr(R~^2))/2, K = skew(R~)
    t = float(np.sum(d2))
    k2 = _up((fRq * fRq * (1 + gR) - t + gam(m, U64) * float(np.sum(np.abs(d2))) + m * m * eR
              + 4 * U64 * (fRq * fRq + abs(t))) * 0.5 * OUT)
    kF = _up(math.sqrt(max(k2, 0.0)))                        # transpose-free; ~sqrt(gam_R/2) ||R~||_F if symmetric
    s4 = _up((kF + math.sqrt(_up(fR2 + G2F) + 2 * kF * kF)) * OUT)     # >= ||sym(R~)||_2 (Schatten-4 from R2^)
    nRq = min(fRq, _up(math.sqrt(rhoR2)), _up((s4 + kF) * OUT))         # >= ||R~||_2
    r_d = _up((min(_up((nRq + dR) * OUT), fR) + phiF) * OUT)            # >= ||X~ X~^T - c0 I||_2  (direct, no premise)
    nE = _up((phiF + dR) * OUT)                                         # >= ||R~ - R||_2
    EM = _up((U32 * (abs(g1) * fR + abs(g2) * fR2) + U32 / (1 - U32) * fM) * OUT)   # binary32 forming of M^
    fMq = _up((fM + dM) * OUT)                                          # >= ||M~||_F >= || |M~| ||_2
    EC = _up((gC * fMq * math.sqrt(rhoA) + 2 * m * math.sqrt(m * n) * eA) * OUT)    # contraction accumulation
    aC = _up((1 + gC) * fMq * math.sqrt(rhoA) + 2 * m * math.sqrt(m * n) * eA)      # >= || |C^| ||_2
    EX = _up((U32 * abs(g0) * math.sqrt(rhoA) + 2 * U32 * (abs(g0) * math.sqrt(rhoA) + aC)) * OUT)  # axpy, |X+| bound

    def tail(L, U):                                           # sigma(X~) in [L, U]  ->  sigma(X+) in [lo, hi]
        r = _up(max(abs(L * L - c0), abs(U * U - c0)) * OUT)            # >= ||R||_2 (exact R = X~X~^T - c0 I)
        sq = _up((2 * min(nRq, r) * nE + nE * nE) * OUT)                # >= ||R~^2 - R^2||_2
        phiM = _up((EM + abs(g1) * phiF + abs(g2) * (G2 + sq)) * OUT)   # >= ||M^ - M||_2, M = h(X~X~^T) - h(c0) I
        post = _up((EX + EC + (dM + phiM) * U + ETA_ELEM) * OUT)        # >= ||X+ - p(X~)||_2
        a, b = _prange(g0, g1, g2, c0, L, U) if L < U else (-math.inf, math.inf)
        ok = lattice_ok and L > 0.0 and a > post
        return (_dn(a - post) if ok else 0.0), _up(max(b, -a) + post), ok, post, phiM

    L = math.sqrt(max(_dn(c0 - r_d), 0.0)) * (1 - 2 * U64)
    U = _up(math.sqrt(_up(c0 + r_d)))
    lo, hi, ok, post, phiM = tail(L, U)
    out = {"L": L, "U": U, "lo": lo, "hi": hi, "certified": ok, "post": post, "r_direct": r_d, "phi_F": phiF,
           "rho_A": rhoA, "alpha_a2_eff": rhoA / (U * U), "rho_R2": rhoR2, "norm_R_ub": nRq, "d_R": dR, "d_M": dM,
           "phi_M": phiM, "E_contr": EC, "E_axpy": EX, "gam_A": gA, "gam_R": gR, "gam_C": gC, "fp8": fp8,
           "first_order": abs(g1) * phiF, "lattice_ok": lattice_ok}
    if interval is not None:                                  # Weyl-propagated enclosure (Lemma R (pre), a posteriori)
        dX = _specub(Xt.astype(np.float64) - np.asarray(X, np.float64))   # >= ||q(X) - X||_2   (R8: omega u)
        Lc, Uc = max(L, _dn(interval[0] - dX)), min(U, _up(interval[1] + dX))
        loc, hic, okc, _, _ = tail(Lc, Uc)
        out.update(d_X=dX, omega_x_eff=dX / ((2.0 ** -4 if fp8 else B1.U187) * Uc), L_cond=Lc, U_cond=Uc,
                   lo_cond=loc, hi_cond=hic, certified_cond=okc, L_prop=_dn(interval[0] - dX), U_prop=_up(interval[1] + dX))
    return Xp, out


def randomized_residual(Q, probes=PROBES, power=POWER, alpha=ALPHA, seed=None):
    """eps with max_i |sigma_i(Q) - 1| <= eps except with probability alpha^-probes over this call's own probes, for any Q
    chosen independently of them (HMT Lemma 4.1 on E^k, E = Q Q^T - I, k = 2 power + 1; binary64 rounding bounded
    rigorously). seed=None draws fresh OS entropy per call; a fixed seed is for tests only (an input built against known
    probes defeats the bound -- kills/wave5_hunter/break_B16_randomized_seed.py)."""
    Q64 = np.asarray(Q, dtype=np.float64)
    m, n = Q64.shape
    Y = np.random.default_rng(seed).standard_normal((m, probes))
    fQ = _up(math.sqrt(_up(float(np.dot(Q64.ravel(), Q64.ravel())) / _dn(1.0 - gam(m * n + 1, U64)))))  # >= || |Q| ||
    cn = lambda Z: np.sqrt(np.sum(Z * Z, axis=0)) * (1.0 + (max(Z.shape[0], m) + 4) * U64)  # noqa: E731 (rounded up)
    k, A, B = 2 * power + 1, [], []      # ||fl(E y) - E y|| <= A_j + B_j ||Q||,  ||Q|| <= sqrt(1 + x) <= 1 + x/2
    for _ in range(k):
        Z = Q64.T @ Y
        Yn = Q64 @ Z - Y
        A.append(_up(float(np.max(gam(n, U64) * fQ * cn(Z) + U64 / (1 - U64) * cn(Yn))) * OUT))
        B.append(_up(float(np.max(gam(m, U64) * fQ * cn(Y))) * OUT))
        Y = Yn
    c, Ymax = alpha * math.sqrt(2.0 / math.pi) * OUT, _up(float(np.max(cn(Y))) * OUT)
    P = lambda x: x ** k * (1 - 4 * k * U64) - c * (Ymax + sum((A[j] + B[j] * (1 + 0.5 * x)) * x ** (k - 1 - j)  # noqa
                                                             for j in range(k))) * OUT
    hi = max(1e-300, (2 * c * Ymax) ** (1.0 / k), 2 * c * (sum(A) + 2 * sum(B)))
    while P(hi) <= 0.0:
        hi *= 2.0
        if hi > 1e300:                                       # leading coefficient <= 0: no certificate
            return {"eps_randomized": math.inf, "E_norm_ub": math.inf, "delta": alpha ** -probes, "probes": probes,
                    "power": power}
    lo = 0.0
    for _ in range(100):                                     # x = ||E|| satisfies P(x) <= 0; keep P(hi) > 0
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if P(mid) <= 0.0 else (lo, mid)
    x = hi
    eps = _up(x / (1.0 + math.sqrt(max(0.0, _dn(1.0 - x))))) if x < 1 else _up(x)
    return {"eps_randomized": eps, "E_norm_ub": x, "delta": alpha ** -probes, "probes": probes, "power": power}


def polar_187_certified(G, kappa=None, rho0=None, nu=None, safe=True, all_stages=False, randomized=False,
                        eps_target=EPS_TARGET, acc=None, seed=None):
    """impl/b1.polar_187 (identical output bits) + a posteriori certificates. all_stages=True also certifies every engine
    stage (diagnostics: stage_bounds, eps_rigorous_cond under the premise sigma(X after prefix) in [rho_key, 1]);
    randomized=True (opt-in) adds Theorem 2. Inputs with max|G| outside [2^-24, 2^24] are pre-scaled by an exact power of
    two (Q is scale-invariant; impl/b1's binary32 norm estimates over/underflow there); info['nu'] refers to the given G."""
    G = np.asarray(G)
    if G.shape[0] > G.shape[1]:
        Q, info = polar_187_certified(G.T, kappa, rho0, nu, safe, all_stages, randomized, eps_target, acc, seed)
        return Q.T, info
    gmax = max(float(G.max()), -float(G.min())) if G.size else 0.0
    if not (math.isfinite(gmax) and gmax > 0.0):
        raise ValueError("G must be finite and nonzero")
    k = 0 if 2.0 ** -24 <= gmax <= 2.0 ** 24 else int(np.frexp(gmax)[1])
    if k:
        G, nu = np.ldexp(np.asarray(G, dtype=np.float64), -k), (None if nu is None else math.ldexp(float(nu), -k))
    m, n = G.shape
    nu = B1.frobenius_upper(G) if nu is None else float(nu)
    if rho0 is None:
        if kappa is None:
            raise ValueError("need kappa or rho0")
        rho0 = B1.power_lower(G) / (nu * float(kappa))
    pre, stages, eps = B1.select_chain(rho0, m, safe)
    X = (np.asarray(G, dtype=np.float64) / nu).astype(F32)
    for c in pre:
        X = B1.stage_b32(X, *c)
    key = next(k for k, v in B1.SR_TABLE.items() if v[1] is stages)
    fp8_ok = B1.OPERAND_FMT == "fp8" and not B1.FP8_ACC.startswith("tc_H100") and B1.FP8_MIN_N <= n <= B1.FP8_MAX_N
    f8 = B1.FP8_STAGES[key] if fp8_ok else ()
    eps = max(eps, B1.FP8_EPS[key]) if f8 else eps
    if B1.ACC_MODEL.endswith("_chain"):
        eps = max(eps, 0.5 * gam(h_acc(n, B1.ACC_MODEL)))
    sbs, iv = [], (key, 1.0)
    for t, s in enumerate(stages):
        if all_stages or t == len(stages) - 1:
            X, sb = certify_stage(X, s, fp8=t in f8, acc=acc, interval=iv if all_stages else None)
            sbs.append(dict(sb, stage=t))
            if all_stages:
                iv = (sb["lo_cond"], sb["hi_cond"]) if sb["certified_cond"] else (0.0, sb["hi_cond"])
        else:
            X = B1.stage_sr(X, *s, fp8=t in f8)
    fin = sbs[-1]
    e, accm = (lambda lo, hi, ok: _up(max(1.0 - lo, hi - 1.0)) if ok else None), _models(False, acc, None)[0]
    eps_rig = e(fin["lo"], fin["hi"], fin["certified"])
    info = {"nu": math.ldexp(nu, k), "scale_exp": k, "rho0": rho0, "prefix_stages": len(pre), "fp8_stages": f8,
            "engine_stages": len(stages), "eps_model": eps, "eps_rigorous": eps_rig, "eps_target": eps_target,
            "certified": eps_rig is not None and eps_rig <= eps_target, "stage_bounds": sbs, "acc_model": accm,
            "rect_gemms": 2 * (len(pre) + len(stages)), "square_gemms": len(pre) + len(stages)}
    if all_stages:                                     # conditional on the design premise of the engine chain
        info["eps_rigorous_cond"] = e(fin["lo_cond"], fin["hi_cond"], fin["certified_cond"])
    if randomized:
        info.update(randomized_residual(X, seed=seed))
        info["certified_randomized"] = info["eps_randomized"] <= eps_target
    return X, info
