"""H3 precision checks: storage form of the soft-Snell halting state (notes/coord-4/h3_precision.md).

Recursion (THM-F1 A6.2/A6.5): W_P = ell_P, W_l = -beta log(lam0 e^{-ell_l/beta} + (1-lam0) e^{-W_{l+1}/beta}),
gate logits a*_l = a0 + (W_{l+1} - ell_l)/beta, a0 = logit(lam0). Arithmetic binary32, state stored per step in
  W~  : w_l = W_l - m              (m = min ell; log space, softmin form of the F1 impl)
  Z~  : z_l = exp(-(W_l - m)/beta) (recentred affine form; guard Delta/beta + L0 <= Z_GUARD)
  Zraw: z_l = exp(-W_l/beta)       (no recentring; range-unsafe, kept to exhibit the failure)
with store in {"f32", "rn" (1,8,7) RN, "sr" (1,8,7) SR} via verify/float_formats.py.  All errors are in LOGIT units
(|dW|/beta, |da|).  Every check raises AssertionError on failure and returns measured numbers; run_all() < 5 s.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from float_formats import rn_1_8_7, sr_1_8_7  # noqa: E402

F32, F64 = np.float32, np.float64
U32 = 2.0 ** -24                    # binary32 unit roundoff
US = 2.0 ** -8                      # (1,8,7) RN unit roundoff
UST = {"f32": 0.0, "rn": US / (1 + US), "sr": 2.0 ** -7}   # sup relative storage error (SR: < 1 ulp)
CF = 4                              # ulp bound assumed for numpy binary32 exp / log / log1p
Z_GUARD = 80.0                      # Z~ is range-safe iff Delta/beta + L0 <= Z_GUARD (exp(-80) > 2^-116)
BETAS = np.logspace(-3, 3, 13)
LAM0S = np.array([1e-3, 0.05, 0.3, 0.7, 0.95, 0.999])
SPREADS = np.array([1e-3, 1.0, 30.0, 1e3])
PS = (8, 16, 48)


def gam(k, u=U32):
    return k * u / (1 - k * u)


KAPPA1 = (gam(CF) + gam(2) / (math.e * (1 - gam(2)))) * (1 + gam(CF + 1)) + gam(CF + 1) * math.log(2)


def _store(x, mode, rng):
    return x if mode == "f32" else rn_1_8_7(x) if mode == "rn" else sr_1_8_7(x, rng)


def instances(P, n_per=6, seed=0):
    """Grid beta x lam0 x spread, n_per random loss vectors each (half uniform, half decreasing); offsets up to 1e3."""
    rng = np.random.default_rng(seed + P)
    B, L, S = np.meshgrid(BETAS, LAM0S, SPREADS, indexing="ij")
    beta, lam0, spr = (np.repeat(v.ravel(), n_per) for v in (B, L, S))
    n = beta.size
    U = rng.random((n, P))
    dec = np.sort(U, -1)[:, ::-1] ** rng.uniform(0.3, 3.0, (n, 1))
    U = np.where((np.arange(n) % 2 == 0)[:, None], U, dec)
    U = (U - U.min(-1, keepdims=True)) / np.maximum(np.ptp(U, -1, keepdims=True), 1e-300)
    off = rng.uniform(-1e3, 1e3, (n, 1))
    ell = (off + spr[:, None] * U).astype(F32)
    return ell, beta.astype(F32), lam0


def reference(ell32, beta32, lam0):
    """binary64 recentred softmin recursion on the exact binary32 inputs."""
    ell, b = ell32.astype(F64), beta32.astype(F64)[:, None]
    m = ell.min(-1, keepdims=True)
    e = ell - m
    L0, L1 = -np.log(lam0)[:, None], -np.log1p(-lam0)[:, None]
    P = ell.shape[1]
    w = np.empty_like(e)
    a = np.zeros((e.shape[0], P - 1))
    w[:, -1] = e[:, -1]
    for l in range(P - 2, -1, -1):
        x, y = e[:, l] + b[:, 0] * L0[:, 0], w[:, l + 1] + b[:, 0] * L1[:, 0]
        w[:, l] = np.minimum(x, y) - b[:, 0] * np.log1p(np.exp(-np.abs(x - y) / b[:, 0]))
        a[:, l] = (y - x) / b[:, 0]
    lam = 0.5 * (1 + np.tanh(a / 2))                       # sigma(a*), overflow-free
    k = np.arange(P)
    logp0 = np.where(k < P - 1, -L0 - k * L1, -(P - 1) * L1)
    g = logp0 - e / b
    gm = g.max(-1, keepdims=True)
    logq = g - gm - np.log(np.exp(g - gm).sum(-1, keepdims=True))
    return dict(e=e, w=w, a=a, lam=lam, m=m, L0=L0, L1=L1, a0=L1 - L0, b=b, logZ=-w / b, logq=logq, logp0=logp0)


def run(ell32, beta32, lam0, form, mode, rng=None):
    """binary32 arithmetic, state stored after every step.  Returns stored state (logit units) and gate logits."""
    rng = rng or np.random.default_rng(1)
    b = beta32[:, None]
    m = ell32.min(-1, keepdims=True) if form != "Zraw" else np.zeros_like(ell32[:, :1])
    e = ell32 - m
    L0, L1 = F32(1) * (-np.log(lam0)).astype(F32)[:, None], (-np.log1p(-lam0)).astype(F32)[:, None]
    P = ell32.shape[1]
    s = np.empty_like(e)
    a = np.empty((e.shape[0], P - 1), F32)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        if form == "W":
            c0, c1 = b * L0, b * L1
            s[:, -1] = _store(e[:, -1], mode, rng)
            for l in range(P - 2, -1, -1):
                x, y = e[:, l] + c0[:, 0], s[:, l + 1] + c1[:, 0]
                v = np.minimum(x, y) - b[:, 0] * np.log1p(np.exp(-np.abs(x - y) / b[:, 0]))
                s[:, l] = _store(v, mode, rng)
                a[:, l] = (y - x) / b[:, 0]
            logZ = -s.astype(F64) / beta32.astype(F64)[:, None]
        else:
            g, a0 = (1.0 - lam0).astype(F32)[:, None], np.log(lam0 / (1 - lam0)).astype(F32)[:, None]
            s[:, -1] = _store(np.exp(-(e[:, -1] / b[:, 0])), mode, rng)
            for l in range(P - 2, -1, -1):
                t = np.exp(-(e[:, l] / b[:, 0] + L0[:, 0]))
                s[:, l] = _store(t + g[:, 0] * s[:, l + 1], mode, rng)
                a[:, l] = (a0[:, 0] - e[:, l] / b[:, 0]) - np.log(s[:, l + 1])
            logZ = np.log(s.astype(F64))
            if form == "Zraw":
                logZ = logZ  # true value is -W/beta (no shift); compared in errors()
    return dict(s=s, a=a, logZ=logZ)


def errors(ref, out, form):
    """Measured |dW|/beta per depth and |da| per gate, logit units (inf where the state over/underflowed)."""
    tz = ref["logZ"] - (ref["m"] / ref["b"] if form == "Zraw" else 0.0)
    with np.errstate(invalid="ignore"):
        eW = np.abs(out["logZ"] - tz)
        ea = np.abs(out["a"].astype(F64) - ref["a"])
    return np.where(np.isfinite(eW), eW, np.inf), np.where(np.isfinite(ea), ea, np.inf)


def bound_Z(ref, mode, raw=False):
    """Rigorous running bound (Thm Z1): relative error R_l of z_l, then |dW_l|/beta <= -log(1-R_l) and |da_l|."""
    ust, e, b, lam = UST[mode], ref["e"] + (ref["m"] if raw else 0.0), ref["b"], ref["lam"]
    L0, a0 = ref["L0"], ref["a0"]
    P = e.shape[1]
    A = gam(4) * (np.abs(e) / b + L0)
    A[:, -1] = gam(2) * np.abs(e[:, -1]) / b[:, 0]
    alpha = np.exp(A) * (1 + gam(CF)) - 1
    R = np.empty_like(e)
    R[:, -1] = (1 + ust) * (1 + alpha[:, -1]) - 1
    for l in range(P - 2, -1, -1):
        X = lam[:, l] * alpha[:, l] + (1 - lam[:, l]) * ((1 + R[:, l + 1]) * (1 + U32) ** 4 - 1)
        R[:, l] = (1 + ust) * (1 + U32) * (1 + X) - 1
    EW = np.where(R < 1, -np.log1p(-np.minimum(R, 1 - 1e-16)), np.inf)
    logZ = ref["logZ"] - (ref["m"] / b if raw else 0.0)
    Ea = EW[:, 1:] * (1 + gam(CF)) + gam(CF + 3) * (np.abs(logZ[:, 1:]) + EW[:, 1:] + 2 * np.abs(e[:, :-1]) / b
                                                     + 2 * np.abs(a0) + np.abs(ref["a"]) + 1)
    return EW, Ea, R


def _G(a, A, B):
    """sup |softmin(x+a', y+b') - softmin(x, y)|/beta over |a'| <= beta A, |b'| <= beta B, lam* = sigma(a) (Lemma W1)."""
    ll, lm = -np.logaddexp(0, -a), -np.logaddexp(0, a)          # log lam*, log(1 - lam*)
    return np.maximum(np.logaddexp(ll + A, lm + B), -np.logaddexp(ll - A, lm - B))


def bound_W(ref, mode):
    """Rigorous running bound (Thm W1) on |dW_l| (absolute) for the W~ form; returns logit units."""
    ust, e, w, b, lam = UST[mode], ref["e"], ref["w"], ref["b"][:, 0], ref["lam"]
    L0, L1 = ref["L0"][:, 0], ref["L1"][:, 0]
    P = e.shape[1]
    D = np.empty_like(e)
    Ea = np.empty((e.shape[0], P - 1))
    D[:, -1] = U32 * e[:, -1] + ust * (1 + U32) * e[:, -1]
    for l in range(P - 2, -1, -1):
        A = gam(4) * (e[:, l] / b + L0)
        B = D[:, l + 1] / b + gam(3) * ((w[:, l + 1] + D[:, l + 1]) / b + L1)
        pre = b * _G(ref["a"][:, l], A, B) + (1 + U32) * b * KAPPA1
        pre = pre + U32 * (w[:, l] + pre)
        D[:, l] = pre + ust * (w[:, l] + pre)
        Ea[:, l] = (1 + gam(2)) * (A + B) + gam(2) * np.abs(ref["a"][:, l])
    return D / b[:, None], Ea


def survival_N(lam, power=1):
    """N_l = sum_{k>=l} prod_{j=l}^{k-1} (1-lam*_j)^power (power 1: expected remaining depth under q*)."""
    P = lam.shape[1] + 1
    N = np.ones((lam.shape[0], P))
    for l in range(P - 2, -1, -1):
        N[:, l] = 1 + (1 - lam[:, l]) ** power * N[:, l + 1]
    return N


def guard_Z(ell32, beta32, lam0):
    return (np.ptp(ell32.astype(F64), -1) / beta32.astype(F64) - np.log(lam0)) <= Z_GUARD


# ------------------------------------------------------------------------------------------------ checks
def check_storage_units(n=200_000, seed=0):
    """RN relative error <= u/(1+u), u = 2^-8; SR unbiased, |rel err| < 2^-7, relative variance <= 2^-16 = u^2."""
    rng = np.random.default_rng(seed)
    x = (rng.uniform(1, 2, n) * 2.0 ** rng.integers(-120, 120, n)).astype(F32)
    rel = np.abs(rn_1_8_7(x).astype(F64) - x) / x
    assert rel.max() <= UST["rn"] * (1 + 1e-12)
    x1 = np.full(20_000, F32(1.2345678))
    d = (sr_1_8_7(x1, rng).astype(F64) - F64(x1[0])) / F64(x1[0])
    assert np.abs(d).max() < 2.0 ** -7 and d.var() <= US ** 2 * 1.05 and abs(d.mean()) <= 4 * d.std() / math.sqrt(d.size)
    return dict(rn_max_rel_over_u=rel.max() / US, sr_var_over_u2=d.var() / US ** 2)


def check_worst_case_bounds(seed=0):
    """Thm Z1 / W1: measured state and logit errors <= rigorous running bounds, every (beta, lam0, P, spread), RN/SR/f32.
    Z~ is asserted only where guard_Z holds, and it is asserted to be finite there."""
    res = {}
    rng = np.random.default_rng(seed)
    for P in PS:
        ell, beta, lam0 = instances(P, n_per=4 if P == 48 else 6, seed=seed)
        ref = reference(ell, beta, lam0)
        ok = guard_Z(ell, beta, lam0)
        for form in ("W", "Z"):
            for mode in ("rn", "sr", "f32"):
                eW, ea = errors(ref, run(ell, beta, lam0, form, mode, rng), form)
                BW, Ba = bound_W(ref, mode) if form == "W" else bound_Z(ref, mode)[:2]
                sel = slice(None) if form == "W" else ok
                assert np.all(np.isfinite(eW[sel])) and np.all(eW[sel] <= BW[sel]), (P, form, mode)
                assert np.all(ea[sel] <= Ba[sel]), (P, form, mode)
                r1 = np.where(BW[sel] > 0, eW[sel] / np.where(BW[sel] > 0, BW[sel], 1), 0)
                r2 = np.where(Ba[sel] > 0, ea[sel] / np.where(Ba[sel] > 0, Ba[sel], 1), 0)
                res[(P, form, mode)] = dict(max_ratio=float(max(r1.max(), r2.max())), max_logit_err=float(ea[sel].max()))
        res[(P, "guard_frac")] = float(ok.mean())
    return res


def check_closed_forms(seed=0):
    """A-priori forms (Cor. 1): with N_l = E*[remaining depth] <= min(P-l+1, 1/(1-kappa)),
    Z~: E_l <= eta_Z N_l (1+c)^(P-l) / (1 - ...),  eta_Z = u_st + alpha_max + 6u;
    W~: E_l <= (u_st (Delta/beta + L0) + 2 kappa1 + 8u (Delta/beta + L0 + L1)) N_l e^{E_max};  kappa = A6.5(b)."""
    res = {}
    for P in PS:
        ell, beta, lam0 = instances(P, n_per=2, seed=seed + 7)
        ref = reference(ell, beta, lam0)
        b = ref["b"][:, 0]
        dlt = np.ptp(ref["e"], -1) / b
        kap = (1 - lam0) / ((1 - lam0) + lam0 * np.exp(-np.minimum(dlt, 700)))
        N = survival_N(ref["lam"])
        with np.errstate(divide="ignore"):
            Nmax = np.minimum(np.arange(P, 0, -1)[None, :], 1 / (1 - kap[:, None]))
        assert np.all(N <= Nmax * (1 + 1e-9))
        ok = guard_Z(ell, beta, lam0)
        for mode in ("rn", "sr"):
            EW, _, _ = bound_Z(ref, mode)
            c = UST[mode] + 5 * U32
            arg = np.minimum(dlt + ref["L0"][:, 0], 700)
            eta = UST[mode] + np.exp(gam(4) * arg) * (1 + gam(CF)) - 1 + 6 * U32
            Rcf = eta[:, None] * N * (1 + c) ** np.arange(P - 1, -1, -1)[None, :]
            CFZ = Rcf / (1 - Rcf)
            assert np.all(EW[ok] <= CFZ[ok] * (1 + 1e-12)), (P, mode)
            BW, _ = bound_W(ref, mode)
            etaW = UST[mode] * (dlt + ref["L0"][:, 0]) + 2 * KAPPA1 + 8 * U32 * (dlt + ref["L0"][:, 0] + ref["L1"][:, 0])
            useful = BW.max(-1) <= 1.0                       # closed form stated for E_max <= 1 (else vacuous)
            CFW = etaW[:, None] * N * math.e
            assert np.all(BW[useful] <= CFW[useful] * (1 + 1e-12)), (P, mode)
            res[(P, mode)] = dict(Z_cf_over_running=float(np.median(CFZ[ok, 0] / EW[ok, 0])),
                                  W_cf_over_running=float(np.median(CFW[useful, 0] / BW[useful, 0])))
    return res


def check_sr_rms(T=160, seed=3):
    """Thm Z2: under SR the Z~ state error is zero-mean (affine recursion, multi-affine in the SR errors) with
    Var(rho_l) <= V_l, V_l = v + (1+v)(1-lam*_l)^2 V_{l+1}, v = u^2 = 2^-16.  Asserts RMS <= 1.2 sqrt(V_1) + f32 slack
    and |mean| <= 4 RMS/sqrt(T) + slack; also reports the RN/SR ratio of the worst errors."""
    res = {}
    for P in PS:
        ell, beta, lam0 = instances(P, n_per=1, seed=seed)
        ok = guard_Z(ell, beta, lam0)
        ell, beta, lam0 = ell[ok], beta[ok], lam0[ok]
        ref = reference(ell, beta, lam0)
        rng = np.random.default_rng(seed + P)
        rho = np.stack([np.exp(run(ell, beta, lam0, "Z", "sr", rng)["logZ"][:, 0] - ref["logZ"][:, 0]) - 1
                        for _ in range(T)])
        v = US ** 2
        V = np.full(ell.shape[0], v)
        for l in range(P - 2, -1, -1):
            V = v + (1 + v) * (1 - ref["lam"][:, l]) ** 2 * V
        slack = bound_Z(ref, "f32")[2][:, 0]
        rms, mean = np.sqrt((rho ** 2).mean(0)), rho.mean(0)
        assert np.all(rms <= 1.2 * np.sqrt(V) + slack), P
        assert np.all(np.abs(mean) <= 4 * rms / math.sqrt(T) + slack + 2 * V), P
        rn = np.abs(errors(ref, run(ell, beta, lam0, "Z", "rn"), "Z")[0][:, 0])
        res[P] = dict(rms_over_bound_max=float((rms / np.sqrt(V)).max()), N2_max=float((V / v).max()),
                      sr_rms_med=float(np.median(rms)), rn_err_med=float(np.median(rn)))
    return res


def check_floor(seed=5):
    """A6.5(a) absolute floor: |z_l - Z~_l| <= (u_st + 8u + alpha)/(lam0 - 5u)  (gamma = 1 - lam0, eta/(1-gamma));
    relative (logit) floor: E_l <= eta_Z / (1 - max_l(1 - lam*_l)) <= eta_Z/(1-kappa).  P = 48, RN."""
    P = 48
    ell, beta, lam0 = instances(P, n_per=2, seed=seed)
    ok = guard_Z(ell, beta, lam0)
    ell, beta, lam0 = ell[ok], beta[ok], lam0[ok]
    ref = reference(ell, beta, lam0)
    out = run(ell, beta, lam0, "Z", "rn")
    Ztrue = np.exp(ref["logZ"])
    alpha = np.exp(gam(4) * (Z_GUARD + 7)) * (1 + gam(CF)) - 1
    absb = (UST["rn"] + 8 * U32 + alpha) / (lam0 - 5 * U32)
    abserr = np.abs(out["s"].astype(F64) - Ztrue).max(-1)
    assert np.all(abserr <= absb)
    eW = errors(ref, out, "Z")[0].max(-1)
    gmax = (1 - ref["lam"]).max(-1)
    c = UST["rn"] + 5 * U32
    eta = (UST["rn"] + alpha + 6 * U32)
    relb = eta / (1 - gmax * (1 + c))
    relb = np.where(gmax * (1 + c) < 1, relb / (1 - np.minimum(relb, 0.5)), np.inf)
    relb = np.minimum(relb, bound_Z(ref, "rn")[0].max(-1))
    assert np.all(eW <= relb)
    return dict(abs_ratio_max=float((abserr / absb).max()), rel_ratio_max=float((eW / relb).max()),
                abs_floor_vs_logit=float(np.median(absb / np.maximum(eW, 1e-30))))


def check_range_and_amplification():
    """Refutations / thresholds:  Zraw over/underflows once |ell|/beta + L0 > ~88 (non-finite logits);
    Z~ underflows once Delta/beta + L0 > ~104 (guard 80 never fires falsely);  W~ in (1,8,7) loses
    u (W-m)/beta per step: logit error >= 1 at Delta/beta = 1e3 (the 1/beta amplification)."""
    ell = np.array([[0.0, 1.0, 0.5, 2.0, 0.25, 1.5, 0.75, 1.0]], F32)
    lam0 = np.array([0.3])
    raw_fail = []
    for off in (0.0, 100.0, -100.0):
        o = run(ell + F32(off), np.array([1.0], F32), lam0, "Zraw", "rn")
        raw_fail.append(not np.all(np.isfinite(o["a"])))
    assert raw_fail == [False, True, True]
    zt = []
    for dl in (60.0, 80.0, 120.0):
        e2 = np.array([[0.0, dl, dl, dl, dl, dl, dl, dl]], F32)
        o = run(e2, np.array([1.0], F32), np.array([0.5]), "Z", "rn")
        zt.append(bool(np.all(np.isfinite(o["a"]))))
    assert zt == [True, True, False]
    e3 = (ell * F32(1000.0)).astype(F32)
    ref = reference(e3, np.array([1.0], F32), lam0)
    eaW = errors(ref, run(e3, np.array([1.0], F32), lam0, "W", "rn"), "W")[1].max()
    e4 = (ell * F32(1.0)).astype(F32)
    ref4 = reference(e4, np.array([1.0], F32), lam0)
    eaZ = errors(ref4, run(e4, np.array([1.0], F32), lam0, "Z", "rn"), "Z")[1].max()
    assert eaW >= 1.0 and eaZ <= 8 * US
    return dict(W187_logit_err_at_Delta_over_beta_1e3=float(eaW), Z187_logit_err_at_Delta_over_beta_2=float(eaZ))


def check_q_star(seed=9):
    """q*: (i) direct binary32 Gibbs softmax of log p0 - e/beta is state-free: |dlog q| <= 2 eps_g + gam(CF+P+4)(3 + log P);
    (ii) via stored hazards, |dlog q_l| <= sum_{j<=l} |da_j| (softplus is 1-Lipschitz) + gam slack."""
    res = {}
    for P in PS:
        ell, beta, lam0 = instances(P, n_per=2, seed=seed)
        ref = reference(ell, beta, lam0)
        b32 = beta[:, None]
        e = ell - ell.min(-1, keepdims=True)
        g = (ref["logp0"].astype(F32) - e / b32).astype(F32)
        gm = g.max(-1, keepdims=True)
        lq = g - gm - np.log(np.exp(g - gm).sum(-1, keepdims=True, dtype=F32))
        err1 = np.abs(lq.astype(F64) - ref["logq"])
        eps_g = gam(4) * (np.abs(ref["logp0"]) + ref["e"] / ref["b"])
        lim = np.exp(np.maximum(ref["logq"], -80))
        b1 = 2 * eps_g.max(-1, keepdims=True) + gam(CF + P + 4) * (3 + math.log(P))
        assert np.all((err1 <= b1) | (lim < 1e-30)), P
        ok = guard_Z(ell, beta, lam0)
        a = run(ell, beta, lam0, "Z", "rn")["a"].astype(F64)
        sp = np.logaddexp(0, a)
        lq2 = np.concatenate([np.zeros((a.shape[0], 1)), -np.cumsum(sp, -1)], -1) \
            - np.concatenate([np.logaddexp(0, -a), np.zeros((a.shape[0], 1))], -1)
        err2 = np.abs(lq2 - ref["logq"])
        Ba = bound_Z(ref, "rn")[1]
        b2 = np.concatenate([np.cumsum(Ba, -1), Ba.sum(-1, keepdims=True)], -1) + 1e-9
        assert np.all(err2[ok] <= b2[ok]), P
        tv = np.abs(np.exp(lq2) - np.exp(ref["logq"])).sum(-1)
        res[P] = dict(direct_max_dlogq=float(err1[lim > 1e-30].max()), hazard_max_dlogq=float(err2[ok].max()),
                      hazard_tv_max=float(tv[ok].max()))
    return res


def check_mc_crossover(seed=11, T=96):
    """Part 2: noisy ell_hat = ell + sigma xi/sqrt(K).  Var(a*_l) >= sigma^2/(K beta^2) exactly (W_{l+1} independent of
    ell_l), so (1,8,7)-SR rounding (RMS <= u sqrt(N2_{l+1})) is below the MC std whenever
    K <= K*_SR = (sigma/beta)^2 / (u^2 N2).  Asserted at K = K*/4: measured rounding RMS <= 0.6 x measured MC std."""
    P, beta, lam0 = 8, np.array([0.1], F32), np.array([0.3])
    rng = np.random.default_rng(seed)
    ell = (rng.random((1, P)) * 1.0).astype(F32)
    sigma = 0.1
    ref = reference(ell, beta, lam0)
    N2 = survival_N(ref["lam"], power=2)
    Kstar = (sigma / float(beta[0])) ** 2 / (US ** 2 * N2[0, 1:].max())
    K = Kstar / 4
    rnd = np.stack([run(ell, beta, lam0, "Z", "sr", rng)["a"][0].astype(F64) - ref["a"][0] for _ in range(T)])
    mc = []
    for _ in range(T):
        eh = (ell + sigma / math.sqrt(K) * rng.standard_normal(ell.shape)).astype(F32)
        mc.append(reference(eh, beta, lam0)["a"][0])
    mc_std = np.std(np.array(mc), 0)
    rr = np.sqrt((rnd ** 2).mean(0))
    assert np.all(mc_std >= 0.75 * sigma / (float(beta[0]) * math.sqrt(K)))
    assert np.all(rr <= 0.6 * mc_std)
    rnW = errors(ref, run(ell, beta, lam0, "W", "rn"), "W")[1][0]
    return dict(Kstar_SR=float(Kstar), ratio_at_Kstar_over_4=float((rr / mc_std).max()),
                W187_rn_err_over_mc_std=float((rnW / mc_std).max()))


def run_all():
    out = {}
    for f in (check_storage_units, check_worst_case_bounds, check_closed_forms, check_sr_rms, check_floor,
              check_range_and_amplification, check_q_star, check_mc_crossover):
        out[f.__name__] = f()
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    for k, v in run_all().items():
        print(k, v)
    print(f"{time.time() - t0:.2f} s")
