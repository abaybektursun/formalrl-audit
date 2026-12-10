"""
B2 precision piece: the final Gram-space contraction Q = mm(W, X) in the (1,8,7)-operand / binary32-accumulate
engine, its two-sided Theta(u*kappa) law, and the remedies (Ozaki-split W, centred contraction, segmented /
restarted Gram accumulation).  All engine arithmetic is verify/float_formats.py.

Conventions: u = 2^-8 (unit roundoff of RN to (1,8,7)), u32 = 2^-24.  X has m rows, n >= m columns.
A Gram-space SEGMENT is:   Xt = rn(X);  A = mm(Xt, Xt^T);  W = H(A) by an m x m polynomial chain;
                           X+ = contraction(W, Xt)          (plain | centred | ozaki | ozaki_centred)
S = 1 segment, plain       = the scheme of break_H14 (2 rectangular products in total);
S = T segments of 1 stage  = the rectangular chain (2T rectangular products; centred == THM-B1 S_R up to b32).
"""
from __future__ import annotations
import functools
import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from float_formats import rn_1_8_7, matmul_1_8_7_acc32 as mmE, ozaki_split_2_1_8_7  # noqa: E402
import b1_npr  # noqa: E402

U = 2.0 ** -8
U32 = 2.0 ** -24
F32 = np.float32


def mmF(a, b):
    return np.matmul(np.asarray(a, F32), np.asarray(b, F32), dtype=F32)


def mmD(a, b):
    return np.asarray(a, np.float64) @ np.asarray(b, np.float64)


MM = {"E": mmE, "F": mmF, "D": mmD}


def gamma(k, u=U32):
    return k * u / (1.0 - k * u)


def orth_err(Q):
    Q = np.asarray(Q, np.float64)
    return float(np.linalg.norm(Q @ Q.T - np.eye(Q.shape[0]), 2))


def omega(Y):
    """measured omega: ||rn(Y) - Y||_2 / (u ||Y||_2)."""
    Y = np.asarray(Y, F32)
    return float(np.linalg.norm(rn_1_8_7(Y).astype(np.float64) - Y, 2) / (U * np.linalg.norm(Y.astype(np.float64), 2)))


# ------------------------------------------------------------------------------------------- test matrices
def orth(rng, n, k):
    return np.linalg.qr(rng.standard_normal((n, k)))[0]


def spec_matrix(rng, m, n, s):
    return (orth(rng, m, m) * np.asarray(s)) @ orth(rng, n, m).T


SPECTRA = {
    "logspaced": lambda m, k: np.logspace(0, -np.log10(k), m),
    "half/half": lambda m, k: np.r_[np.ones(m // 2), np.ones(m - m // 2) / k],
    "one small": lambda m, k: np.r_[np.ones(m - 1), 1.0 / k],
}


# ------------------------------------------------------------------------------------------- Task 1
def final_contraction_bound(kappa, om_W, om_X, m, n, u=U, u32=U32):
    """Theorem P1 (upper): eta and the bound 2 eta + eta^2 on ||Qhat Qhat^T - I||_2 when W X0 has orthonormal rows."""
    eta = kappa * ((1 + om_W * u) * (1 + om_X * u) * (1 + m * gamma(n, u32)) - 1.0)
    return eta, 2 * eta + eta * eta


def exact_W(X0):
    """W = (X0 X0^T)^{-1/2} in binary64 (symmetric choice; W X0 has orthonormal rows)."""
    A = mmD(X0, X0.T)
    lam, V = np.linalg.eigh(A)
    return (V / np.sqrt(lam)) @ V.T


# --- the 2 x 2 commutant lower bound ----------------------------------------------------------------------
def f187_grid(lo, hi):
    """all positive (1,8,7) numbers in [lo, hi] (normal range)."""
    out = []
    e = math.floor(math.log2(lo)) - 1
    while 2.0 ** e <= hi:
        mant = np.arange(128) / 128.0 + 1.0
        v = mant * 2.0 ** e
        out.append(v[(v >= lo) & (v <= hi)])
        e += 1
    return np.concatenate(out)


def lb_instance(a, b):
    """X-block S = [[a,b],[b,a]] (a > b > 0, both (1,8,7)).  Returns dict with
       kappa, err_rn  = error of mm(rn(S^-1), S)        (what every converged Gram method produces), and
       L_star        = min over ALL (1,8,7) circulants [[x,y],[y,x]] of ||(C S)(C S)^T - I||_2  (capped at 0.5),
       i.e. the best ANY method in the commutant algebra of A0 can achieve with an entrywise-(1,8,7) operand."""
    a = float(a); b = float(b)
    det = a * a - b * b
    p, q = a / det, b / det          # S^-1 = [[p, -q], [-q, p]]
    kappa = (a + b) / (a - b)

    def err(x, y):                   # C = [[x, y], [y, x]]; C S eigenvalues (x+y)(a+b), (x-y)(a-b)
        lp = (x + y) * (a + b)
        lm = (x - y) * (a - b)
        return np.maximum(np.abs(lp * lp - 1.0), np.abs(lm * lm - 1.0))

    pr, qr = float(rn_1_8_7(np.float32(p))), float(rn_1_8_7(np.float32(q)))
    e_rn = float(err(pr, -qr))
    cap = 0.5                        # error <= cap forces x in [sqrt(.5) p, sqrt(1.5) p], -y in a bounded range
    xs = f187_grid(math.sqrt(1 - cap) * p * 0.999, math.sqrt(1 + cap) * p * 1.001)
    s_lo, s_hi = math.sqrt(1 - cap) / (a + b), math.sqrt(1 + cap) / (a + b)
    d_lo, d_hi = math.sqrt(1 - cap) / (a - b), math.sqrt(1 + cap) / (a - b)
    ylo, yhi = (d_lo - s_hi) / 2 * 0.999, (d_hi - s_lo) / 2 * 1.001   # -y range
    ys = -f187_grid(max(ylo, 1e-30), yhi)
    E = err(xs[:, None], ys[None, :])
    L = float(min(E.min(), cap))
    i, j = np.unravel_index(np.argmin(E), E.shape)
    return {"a": a, "b": b, "kappa": kappa, "err_rn": e_rn, "L_star": L, "argmin": (float(xs[i]), float(ys[j])),
            "n_candidates": int(E.size)}


def lb_exact_fraction(a, b, x, y):
    """exact rational ||(C S)(C S)^T - I||_2 for C = [[x,y],[y,x]], S = [[a,b],[b,a]] (no binary32 rounding:
       x a + y b has <= 2 terms of <= 16 significant bits and is exact in binary32 for the instances used)."""
    from fractions import Fraction as Fr
    a, b, x, y = map(Fr, (a, b, x, y))
    lp, lm = (x + y) * (a + b), (x - y) * (a - b)
    return max(abs(lp * lp - 1), abs(lm * lm - 1))


def lb_block_matrix(a, b, m, n):
    """X0 = [I_{m/2} (x) S, 0] in R^{m x n}: all entries (1,8,7), kappa = (a+b)/(a-b), W* = I (x) S^-1."""
    S = np.array([[a, b], [b, a]])
    X = np.zeros((m, n))
    X[:, :m] = np.kron(np.eye(m // 2), S)
    Wst = np.kron(np.eye(m // 2), np.linalg.inv(S))
    return X, Wst


# ------------------------------------------------------------------------------------------- polynomial chains
_CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "b2_stage_cache.json")
try:
    import json as _json
    _STAGES = {float(k): (tuple(v[0]), float(v[1])) for k, v in _json.load(open(_CACHE_FILE)).items()}
except Exception:  # pragma: no cover
    _STAGES = {}


def greedy_stage(rho_key: float):
    """noise-free greedy quintic for [rho_key, 1] (b1_npr.solve_stage, upper-anchored), memoised on disk."""
    if rho_key not in _STAGES:
        st = b1_npr.solve_stage(rho_key, d=5)
        _STAGES[rho_key] = (tuple(st["coeffs"]), float(st["r_lo"]))
    return _STAGES[rho_key]


def save_stage_cache():
    import json as _json
    _json.dump({repr(k): [list(v[0]), v[1]] for k, v in _STAGES.items()}, open(_CACHE_FILE, "w"))


def stage_for(rho):
    """greedy (noise-free, upper-anchored) quintic for [rho_g, 1] with rho_g <= rho on a log grid (64/decade):
       by monotonicity of the certified ratio in rho it is valid for [rho, 1]."""
    rho = float(min(max(rho, 1e-12), 1 - 1e-12))
    if rho > 0.999999:
        return (1.875, -1.25, 0.375), 1.0
    if rho <= 0.5:
        k = math.floor(math.log10(rho) * 64.0) / 64.0
        return greedy_stage(round(10.0 ** k, 15))
    k = math.ceil(math.log10(1.0 - rho) * 64.0) / 64.0          # snap 1 - rho UP  => rho_g <= rho
    return greedy_stage(round(1.0 - min(10.0 ** k, 0.5), 15))


def pval(c, x):
    x = np.asarray(x, np.float64)
    y = x * x
    return x * (c[0] + c[1] * y + c[2] * y * y)


def seg_scalar(stages, x):
    """composite scalar map g of a segment (stages given as (c1,c3,c5) for input top 1, plus gauge tau, scale s)."""
    for c in stages:
        x = pval(c, x)
    return x


# ------------------------------------------------------------------------------------------- Gram-space segment
def gram_chain(A, stages, mode="F"):
    """W = H(A) = prod q_t(A_t) with q_t(a) = c1 + c3 a + c5 a^2, A_{t+1} = q_t A_t q_t (all m x m)."""
    mm = MM[mode]
    dt = np.float64 if mode == "D" else F32
    A = np.asarray(A, dt)
    m = A.shape[0]
    I = np.eye(m, dtype=dt)
    W = None
    for t, c in enumerate(stages):
        q = (dt(c[0]) * I + dt(c[1]) * A + dt(c[2]) * mm(A, A)).astype(dt)
        W = q if W is None else mm(q, W).astype(dt)
        if t < len(stages) - 1:
            A = mm(q, mm(A, q)).astype(dt)
            A = ((A + A.T) * dt(0.5)).astype(dt)
    return W


def contract(W, Xt, how="plain", w0=0.0):
    """engine contraction of an m x m W with the (1,8,7) matrix Xt (rn(Xt) == Xt)."""
    W = np.asarray(W, F32)
    if how == "plain":
        return mmE(W, Xt)
    m = W.shape[0]
    if how in ("centred", "ozaki_centred"):
        M = (W - F32(w0) * np.eye(m, dtype=F32)).astype(F32)
        base = F32(w0) * Xt
    else:
        M, base = W, None
    if how in ("ozaki", "ozaki_centred"):
        hi, lo = ozaki_split_2_1_8_7(M)
        P = (mmE(hi, Xt) + mmE(lo, Xt)).astype(F32)
    else:
        P = mmE(M, Xt)
    return P if base is None else (base + P).astype(F32)


def rect_products(how):
    return {"plain": 1, "centred": 1, "ozaki": 2, "ozaki_centred": 2}[how]


# ------------------------------------------------------------------------------------------- certified design
def design_schedule(rho0, S, how="centred", c_W=1.0, f_gram=0.0, om_X=1.0, eps_chain=1e-6, K=14, first_rounded=True,
                    calibrated=False):
    """Greedy segment schedule in the multiplicative certified-interval model (Lemma S).
    Segment s receives certified ratio r (top normalised to 1); stages are added (up to K) while they increase the
    certified OUTPUT ratio of the segment after its own contraction noise
        phi(G) = c_W u * spread,  spread = (Hmax - Hmin)/(2 Hmin) [centred] | Hmax/Hmin [plain]   (Ozaki: u^2)
    and Gram noise eta = f_gram / r'^2.  The last segment runs to convergence (residual <= eps_chain) and is
    rescaled so that its interval is centred at 1.  Returns list of segment dicts and the certified final error."""
    segs = []
    r = rho0
    for s in range(S):
        last = (s == S - 1)
        lo_in = r - (0.0 if (s == 0 and first_rounded) else om_X * U)   # rounding of the iterate (Weyl)
        hi_in = 1.0 + (0.0 if (s == 0 and first_rounded) else om_X * U)
        lo_in = max(lo_in, 1e-12)
        eta0 = f_gram / (lo_in * lo_in) if lo_in > 0 else 1.0
        eta = eta0
        best = None
        stages = []
        rr = lo_in / hi_in
        for k in range(1, K + 1):
            c, rr_next = stage_for(rr)
            if k == 1:
                c = (c[0] / hi_in, c[1] / hi_in ** 3, c[2] / hi_in ** 5)   # gauge: input top hi_in
            stages.append(c)
            rr = rr_next
            if calibrated:   # first-order cancellation: Gram error acts with weight |1 - x g'(x)/g(x)| at the bottom
                hx = 1e-6 * lo_in
                el = (math.log(seg_scalar(stages, lo_in + hx)) - math.log(seg_scalar(stages, lo_in - hx))) / \
                     (math.log(lo_in + hx) - math.log(lo_in - hx))
                eta = min(eta0 * abs(1.0 - el), 0.99)
                xlo = lo_in
            else:
                xlo = lo_in * math.sqrt(max(1 - eta0, 1e-12))
            xs = np.geomspace(max(xlo, 1e-12), hi_in, 4000)
            g = seg_scalar(stages, xs)
            H = g / xs
            Hmin, Hmax = float(H.min()), float(H.max())
            glo, ghi = float(g.min()), float(g.max())
            if last:
                sc = 2.0 / (glo + ghi)
            else:
                sc = 1.0 / ghi
            Hmin_s, Hmax_s, glo_s, ghi_s = Hmin * sc, Hmax * sc, glo * sc, ghi * sc
            w0 = 0.5 * (Hmin_s + Hmax_s) if how in ("centred", "ozaki_centred") else 0.0
            spread = max(abs(Hmax_s - w0), abs(Hmin_s - w0)) / Hmin_s
            uu = U * U if how.startswith("ozaki") else U
            phi = c_W * uu * spread
            lo_out = glo_s * math.sqrt(max(1 - eta, 0.0)) * (1 - phi)
            hi_out = ghi_s * math.sqrt(1 + eta) * (1 + phi)
            cand = {"stages": list(stages), "scale": sc, "w0": w0, "phi": phi, "eta": eta, "G": Hmax / Hmin,
                    "lo": lo_out, "hi": hi_out, "ratio": lo_out / hi_out, "k": k}
            if last:
                best = cand
                if 1 - rr <= eps_chain:
                    break
            else:
                if best is None or cand["ratio"] > best["ratio"]:
                    best = cand
                if 1 - rr <= eps_chain:
                    break
        segs.append(best)
        r = best["ratio"]
        if r <= 0:
            return segs, float("inf")
    lo, hi = segs[-1]["lo"], segs[-1]["hi"]
    eps = max(hi * hi - 1.0, 1.0 - lo * lo)
    return segs, eps


def run_schedule(X0, segs, how="centred", mode="F", return_all=False):
    """execute a designed schedule in the engine; X0 normalised (top <= 1).  Returns Q (binary32)."""
    X = np.asarray(X0, F32)
    errs = []
    for sg in segs:
        Xt = rn_1_8_7(X)
        A = mmE(Xt, Xt.T)
        W = gram_chain(A, sg["stages"], mode)
        W = (np.asarray(W, np.float64) * sg["scale"]).astype(F32)
        X = contract(W, Xt, how, sg["w0"])
        errs.append(X)
    return (X, errs) if return_all else X


def rect_chain_schedule(rho0, T, how="centred", c_W=1.0, **kw):
    """the rectangular chain = T segments of ONE stage each (Gram + contraction per stage)."""
    return design_schedule(rho0, T, how=how, c_W=c_W, K=1, **kw)


# ------------------------------------------------------------------------------------------- cost model
def segment_cost(m, n, k, how="centred"):
    """FLOPs of one segment with k Gram-space quintic stages: Gram (2 m^2 n), contraction(s) (2 m^2 n each),
       m x m work: A^2 per stage (k), W update (k-1), A update q A q (2(k-1)) -> (4k-3) square products."""
    rect = 1 + rect_products(how)
    return rect, rect * 2 * m * m * n + (4 * k - 3) * 2 * m ** 3 + 4 * m * n


def rect_stage_cost(m, n):
    """one rectangular-chain quintic stage (THM-B1 F_stage): 2 rect + 1 square."""
    return 2, 4 * m * m * n + 2 * m ** 3 + 2 * m * m + 2 * m * n


def schedule_cost(m, n, ks, how):
    R = F = 0
    for k in ks:
        r, f = segment_cost(m, n, k, how)
        R += r
        F += f
    return R, F


def wire_scalars(m, S, P=4, broadcast_W=False, n_rect_W=1):
    """per segment: one Gram all-reduce 2(P-1) m(m+1)/2; W is recomputed redundantly on every shard (replicated
       m x m work, as in THM-B1) unless broadcast_W, in which case add m^2 (P-1) per W slice."""
    w = S * 2 * (P - 1) * m * (m + 1) // 2
    if broadcast_W:
        w += S * n_rect_W * m * m * (P - 1)
    return w


def workspace_bytes(m, n, how="centred"):
    """binary32 scalars x 4: X and X+ (2 mn), A, A_t temp, q, W (4 m^2) (+2 m^2 (1,8,7) halves for Ozaki slices)."""
    extra = m * m if how.startswith("ozaki") else 0     # W_hi, W_lo as two 2-byte arrays = one fp32 array
    return 4 * (2 * m * n + 4 * m * m + extra)


# ------------------------------------------------------------------------------------------- Tikhonov-shifted segments
def full_chain(rho, eps_chain=1e-7, K=16):
    """greedy quintic stages from ratio rho to residual <= eps_chain (upper-anchored)."""
    st, r = [], rho
    for _ in range(K):
        c, r = stage_for(r)
        st.append(c)
        if 1 - r <= eps_chain:
            break
    return st, r


def tik_segment_model(r, G, last, om_W=1.0, f_gram=0.0, eps_chain=1e-7, how="centred"):
    """One shifted segment in the multiplicative model (Lemma S + Prop. T).  Input certified ratio r (top 1).
    mu = 1/G^2 (mu = 0 for G = inf); W ~ sqrt(1+mu) (A + mu I)^{-1/2};  H in [1, Geff], Geff = sqrt((1+mu)/(r^2+mu))."""
    mu = 0.0 if not np.isfinite(G) else 1.0 / (G * G)
    Geff = math.sqrt((1 + mu) / (r * r + mu))
    _, rc = full_chain(math.sqrt((r * r + mu) / (1 + mu)), eps_chain)
    e = (1 - rc) / (1 + rc)
    uu = U * U if how.startswith("ozaki") else U
    if how in ("centred", "ozaki_centred"):
        phi = om_W * uu * (Geff - 1) / 2
    else:
        phi = om_W * uu * Geff
    phi += 0.5 * f_gram * min(Geff, 1 / max(r, 1e-300)) ** 2 * (1 if not last or mu > 0 else 1)
    lo = r * Geff * (1 - e) * (1 - phi)
    hi = (1 + e) * (1 + phi)
    return {"mu": mu, "Geff": Geff, "e": e, "phi": phi, "lo": lo, "hi": hi, "ratio": lo / hi}


def design_tikhonov(rho0, S, om_W=1.0, f_gram=0.0, how_last="centred", eps_chain=1e-7, Ggrid=None, om_X=1.0):
    """greedy optimal shifted-segment schedule: segments 1..S-1 choose G maximising the certified next ratio
    (monotone recursion => greedy is optimal for fixed S, cf. THM-B1 Thm 1), segment S is unshifted (mu = 0)."""
    if Ggrid is None:
        Ggrid = np.geomspace(1.5, 1e6, 241)
    segs, r = [], rho0
    for s in range(S - 1):
        if s > 0:   # Weyl inflation by the rounding X -> rn(X) of the iterate (the input X0 is already rn(X0))
            r = (r - om_X * U) / (1 + om_X * U)
        best = dict(tik_segment_model(r, float("inf"), False, om_W, f_gram, eps_chain), G=float("inf"))
        for G in Ggrid:
            if G > 2.0 / r:
                break
            mdl = tik_segment_model(r, G, False, om_W, f_gram, eps_chain)
            if mdl["ratio"] > best["ratio"]:
                best = dict(mdl, G=float(G))
        best["r_in"] = r
        segs.append(best)
        r = best["ratio"]
        if r <= 0:
            return segs, float("inf")
    if S > 1:
        r = (r - om_X * U) / (1 + om_X * U)
    if r <= 0:
        return segs, float("inf")
    mdl = tik_segment_model(r, float("inf"), True, om_W, f_gram, eps_chain, how=how_last)
    mdl.update(G=float("inf"), r_in=r)
    segs.append(mdl)
    eps = max((1 + mdl["e"]) ** 2 * (1 + mdl["phi"]) ** 2 - 1, 1 - (1 - mdl["e"]) ** 2 * (1 - mdl["phi"]) ** 2)
    return segs, eps


def run_tikhonov(Xt0, segs, how_last="centred", mode="F", how_mid="centred", safety=0.9, top0=1.0):
    """execute shifted segments.  Segment i normalises its shifted Gram by the certified top tau_i^2 (tau_0 = top0,
    tau_i = model 'hi' of segment i-1 times (1 + 2u)), and designs its chain for safety * (certified ratio)."""
    X = np.asarray(Xt0, F32)
    m = X.shape[0]
    tau = top0
    for i, sg in enumerate(segs):
        last = (i == len(segs) - 1)
        Xt = rn_1_8_7(X)
        A = mmE(Xt, Xt.T)
        mu = sg["mu"]
        r = sg["r_in"] * safety
        As = ((A + F32(mu * tau * tau) * np.eye(m, dtype=F32)) * F32(1.0 / (tau * tau * (1.0 + mu)))).astype(F32)
        stages, rc = full_chain(math.sqrt((r * r + mu) / (1 + mu)))
        W = gram_chain(As, stages, mode)           # ~ As^{-1/2}:  W Xt has sing. values sqrt(1+mu) y/sqrt(y^2+mu), y = x/tau
        scale = 1.0 / tau
        if last:
            scale *= 2.0 / (1.0 + rc)               # centre the final chain residual
        W = (np.asarray(W, np.float64) * scale).astype(F32)
        Geff = math.sqrt((1 + mu) / (sg["r_in"] ** 2 + mu))      # centre from the certified (not safety) interval
        w0 = 0.5 * (1.0 + Geff) * scale
        how = how_last if last else how_mid
        X = contract(W, Xt, how, w0 if "centred" in how else 0.0)
        tau = sg["hi"] * (1 + 2 * U)
    return X
