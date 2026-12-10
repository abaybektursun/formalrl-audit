"""
H2 reference: randomized Walsh-Hadamard transform (RHT) + block-scaled E2M1 (FP4) quantization.

Pure numpy (mpmath only inside ``self_check``). Importing this module has no side effects.

Conventions (shared with notes/coord-4/h2_theory.md)
----------------------------------------------------
* E2M1 magnitude grid G = {0, 0.5, 1, 1.5, 2, 3, 4, 6}; code index k = 0..7, mantissa bit = k & 1.
* RN_G(r): round to nearest grid point; ties go to the EVEN code (mantissa bit 0), as for OCP MX
  conversions: 0.25->0, 0.75->1, 1.25->1, 1.75->2, 2.5->2, 3.5->4, 5->4 (sign symmetric).
  |r| > 6 saturates to 6 (FP4 has no Inf/NaN). ``tie="float_formats"`` reproduces
  verify/float_formats.quantize_fp4_e2m1_block, whose argmin over an ascending grid breaks ties toward
  -inf (0.75 -> 0.5 but -0.75 -> -1). The two rules differ only on exact ties.
* fwht: orthonormal Sylvester (natural-order) Hadamard, H = H_2^{(x)m} / 2^{m/2}, along the last axis.
  rht(x, d) = H (d * x); irht(y, d) = d * (H y)  (H is symmetric and orthogonal).
* Block scale s > 0 per block of b consecutive entries along the last axis; xhat = s * RN_G(x / s).
  scale modes:
    amax_exact     s = amax/6 in binary64
    amax_187       s = rn_1_8_7(fp32(amax)/6) exactly as float_formats; |x/s| <= 6/(1-2^-8) can exceed 6
                   and then saturates (error <= 0.0235 s per element)
    amax_e8m0      s = 2^ceil(log2(amax/6))   (power of two rounded UP: no saturation, amax/s in (3, 6])
    amax_e8m0_ocp  s = 2^(floor(log2 amax) - 2)  (OCP MX v1.0 rule: amax/s in [4, 8); (6,8) saturates)
    mse_opt_exact  exact global minimiser over s > 0 of f(s) = sum_i (x_i - s RN_G(x_i/s))^2
    mse_opt_e8m0   exact minimiser of f over s in {2^k : k integer}
    four_over_six  the better (smaller f) of s = amax/6 and s = amax/4 (binary64 scales)
* mse_opt_exact algorithm. f is continuous in s (at a breakpoint the two candidate codes are equidistant)
  and is a quadratic V - 2 s A + s^2 B on each interval between consecutive breakpoints
  s = |x_i| / m_k, m in {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5} (M = 7b breakpoints; the saturation
  region |x/s| > 5 is just the top code 6 and adds no breakpoint). With A = sum |x_i| c_i,
  B = sum c_i^2 for the codes c_i that are constant on the interval, the minimiser on the interval is
  clip(A/B, interval). Enumerating all M+1 intervals (sorted sweep, O(b log b)) gives the global minimum;
  the best 3 interval candidates are re-evaluated by direct summation to remove cancellation in V - 2sA + s^2B.
"""
from __future__ import annotations

import math
import numpy as np

GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
MIDS = 0.5 * (GRID[1:] + GRID[:-1])  # [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
U_187 = 2.0 ** -8  # unit roundoff of (1,8,7) round-to-nearest

SCALE_MODES = ("amax_exact", "amax_187", "amax_e8m0", "amax_e8m0_ocp",
               "mse_opt_exact", "mse_opt_e8m0", "four_over_six")
# bytes needed to store one block scale (exact scales are accounted as binary32)
SCALE_BYTES = {"amax_exact": 4, "amax_187": 2, "amax_e8m0": 1, "amax_e8m0_ocp": 1,
               "mse_opt_exact": 4, "mse_opt_e8m0": 1, "four_over_six": 4}


# ----------------------------------------------------------------------------------------------
# Walsh-Hadamard
# ----------------------------------------------------------------------------------------------
def _log2_exact(n: int) -> int:
    m = int(n).bit_length() - 1
    if n <= 0 or (1 << m) != n:
        raise ValueError(f"length {n} is not a power of two")
    return m


def fwht(x, normalize: bool = True, round_fn=None):
    """Fast Walsh-Hadamard transform along the last axis (natural/Sylvester order).

    normalize=True gives the orthonormal H = H_2^{(x)m}/2^{m/2}. Cost: n*log2(n) additions/subtractions
    (+ n multiplications for the normalisation, which can be folded into a block scale).
    round_fn: if given (e.g. float_formats.rn_1_8_7), the input and the output of every butterfly stage
    are rounded with it, and the final scaling uses c = round_fn(2^{-m/2}) followed by one more rounding
    (exact when m is even). Stage arithmetic is done in float32 when round_fn is given: a+b of two
    (1,8,7) numbers rounded to binary32 and then to (1,8,7) is correctly rounded because
    24 >= 2*8 + 2 (double rounding is innocuous, Figueroa 1995).
    """
    if round_fn is None:
        y = np.array(x, dtype=np.float64, copy=True)
    else:
        y = np.asarray(round_fn(np.asarray(x, dtype=np.float32)), dtype=np.float32).copy()
    n = y.shape[-1]
    m = _log2_exact(n)
    lead = y.shape[:-1]
    y = y.reshape(-1, n)
    h = 1
    while h < n:
        y = y.reshape(y.shape[0], n // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = np.stack((a + b, a - b), axis=2)
        if round_fn is not None:
            y = np.asarray(round_fn(y), dtype=np.float32)
        h *= 2
    y = y.reshape(lead + (n,))
    if normalize:
        if round_fn is None:
            y = y * (2.0 ** (-0.5 * m))
        else:
            c = np.asarray(round_fn(np.float32(2.0 ** (-0.5 * m))), dtype=np.float32)
            y = np.asarray(round_fn(y * c), dtype=np.float32)
    return y


def rademacher(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(np.array([-1.0, 1.0]), size=n)


def rht(x, signs):
    """Randomized Hadamard transform y = H D x along the last axis."""
    return fwht(np.asarray(x, dtype=np.float64) * signs)


def irht(y, signs):
    """Inverse (= adjoint) of rht: x = D H y."""
    return fwht(y) * signs


def rht_blockwise(x, signs, r: int):
    """Block-diagonal RHT: independent size-r RHTs on consecutive length-r segments of the last axis.
    signs has the full length n."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    z = (x * signs).reshape(x.shape[:-1] + (n // r, r))
    return fwht(z).reshape(x.shape)


def irht_blockwise(y, signs, r: int):
    y = np.asarray(y, dtype=np.float64)
    n = y.shape[-1]
    z = fwht(y.reshape(y.shape[:-1] + (n // r, r))).reshape(y.shape)
    return z * signs


# ----------------------------------------------------------------------------------------------
# E2M1 rounding
# ----------------------------------------------------------------------------------------------
def e2m1_code_index(a, tie: str = "even", negative=None):
    """Code index 0..7 of RN_G(|r|) for magnitudes a = |r| (saturating at 7 <-> 6).

    tie="even": ties to even code index (OCP MX). tie="float_formats": ties to the smaller magnitude for
    r >= 0 and to the larger magnitude for r < 0 (pass ``negative`` = (r < 0)).
    """
    a = np.asarray(a, dtype=np.float64)
    idx = np.searchsorted(MIDS, a, side="left")  # number of midpoints strictly below a
    j = np.minimum(idx, len(MIDS) - 1)
    is_tie = (idx < len(MIDS)) & (a == MIDS[j])
    if tie == "even":
        bump = is_tie & (idx % 2 == 1)
    elif tie == "float_formats":
        if negative is None:
            raise ValueError("tie='float_formats' needs the sign mask")
        bump = is_tie & np.asarray(negative)
    else:
        raise ValueError(tie)
    return idx + bump.astype(idx.dtype)


def e2m1_round(v, tie: str = "even"):
    """RN_G(v) on the signed E2M1 grid with saturation at +-6 (see module docstring for ties)."""
    v = np.asarray(v, dtype=np.float64)
    k = e2m1_code_index(np.abs(v), tie=tie, negative=(v < 0))
    return np.copysign(GRID[k], v)


# ----------------------------------------------------------------------------------------------
# scales
# ----------------------------------------------------------------------------------------------
def _rn_1_8_7(x):
    # local import keeps this module importable without sys.path tweaks when float_formats is not needed
    try:
        from float_formats import rn_1_8_7
    except ImportError:  # pragma: no cover
        from verify.float_formats import rn_1_8_7
    return rn_1_8_7(x)


def _block_sse(v, s, tie="even"):
    """f(s) = sum (v - s RN_G(v/s))^2 along the last axis; s broadcastable to v[..., :1]."""
    q = e2m1_round(v / s, tie=tie)
    return np.sum((v - s * q) ** 2, axis=-1)


def _pow2_ceil(r):
    """2^ceil(log2 r) for r > 0, exact."""
    mant, e = np.frexp(r)  # r = mant 2^e, mant in [0.5, 1)
    k = np.where(mant == 0.5, e - 1, e)
    return np.ldexp(1.0, k)


def _pow2_floor_log2(a):
    mant, e = np.frexp(a)
    return e - 1  # floor(log2 a)


def mse_opt_scale_blocks(V, refine: int = 3, tie: str = "even"):
    """Exact global minimiser of f(s) for every row of V (shape (K, b)).

    Returns (s, f): s > 0 (s = 1 for an all-zero row, f = 0).
    """
    V = np.asarray(V, dtype=np.float64)
    K, b = V.shape
    a = np.abs(V)
    V2 = np.sum(a * a, axis=1)
    nm = len(MIDS)
    bp = (a[:, :, None] / MIDS[None, None, :]).reshape(K, b * nm)            # breakpoints in s
    dA = (a[:, :, None] * np.diff(GRID)[None, None, :]).reshape(K, b * nm)  # code k -> k+1 changes A
    dB = np.broadcast_to(np.diff(GRID ** 2)[None, None, :], (K, b, nm)).reshape(K, b * nm)
    order = np.argsort(-bp, axis=1, kind="stable")                          # decreasing s
    t = np.take_along_axis(bp, order, axis=1)
    A = np.cumsum(np.take_along_axis(dA, order, axis=1), axis=1)
    B = np.cumsum(np.take_along_axis(dB, order, axis=1), axis=1)
    upper = t
    lower = np.concatenate([t[:, 1:], np.zeros((K, 1))], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_star = np.clip(A / B, lower, upper)
    f = V2[:, None] - 2.0 * s_star * A + s_star * s_star * B
    f = np.where(s_star > 0, f, np.inf)
    # refine: re-evaluate the best `refine` candidates by direct summation
    r = min(refine, f.shape[1])
    cand = np.argpartition(f, r - 1, axis=1)[:, :r]
    s_c = np.take_along_axis(s_star, cand, axis=1)                           # (K, r)
    s_c = np.where(np.isfinite(s_c) & (s_c > 0), s_c, 1.0)
    f_c = _block_sse(V[:, None, :], s_c[:, :, None], tie=tie)                # (K, r)
    best = np.argmin(f_c, axis=1)
    s_best = s_c[np.arange(K), best]
    f_best = f_c[np.arange(K), best]
    zero = V2 == 0
    s_best = np.where(zero, 1.0, s_best)
    f_best = np.where(zero, 0.0, f_best)
    return s_best, f_best


def mse_opt_scale(v, tie: str = "even"):
    """Exact global minimiser s* > 0 of sum (v_i - s RN_G(v_i/s))^2 for one block v. Returns (s*, f(s*))."""
    s, f = mse_opt_scale_blocks(np.asarray(v, dtype=np.float64)[None, :], tie=tie)
    return float(s[0]), float(f[0])


def mse_opt_e8m0_blocks(V, tie: str = "even", return_count: bool = False):
    """Exact best power-of-two scale per row. Search k upward from ceil(log2(amax/6)) to the first k with
    2^k >= 4 amax (beyond which f = sum v^2, the maximum), and downward until the monotone lower bound
    LB(s) = sum_{|v| > 6s} (|v| - 6s)^2 reaches the incumbent (f(s) >= LB(s) and LB is decreasing in s)."""
    V = np.asarray(V, dtype=np.float64)
    a = np.abs(V)
    amax = a.max(axis=1)
    K = V.shape[0]
    pos = amax > 0
    am = np.where(pos, amax, 1.0)
    k0 = np.log2(_pow2_ceil(am / 6.0)).astype(np.int64)
    k0 = np.where(am > 6.0 * np.ldexp(1.0, k0), k0 + 1, k0)
    k_top = np.log2(_pow2_ceil(4.0 * am)).astype(np.int64)
    best_f = np.full(K, np.inf)
    best_s = np.ones(K)
    n_eval = np.zeros(K, dtype=np.int64)
    for dk in range(int((k_top - k0).max()) + 1):           # upward (no saturation region)
        k = k0 + dk
        act = k <= k_top
        s = np.ldexp(1.0, k)
        f = _block_sse(V, s[:, None], tie=tie)
        n_eval += act
        upd = act & (f < best_f)
        best_f = np.where(upd, f, best_f)
        best_s = np.where(upd, s, best_s)
    k = k0 - 1
    active = pos.copy()
    while np.any(active):                                    # downward with pruning
        s = np.ldexp(1.0, k)
        lb = np.sum(np.maximum(a - 6.0 * s[:, None], 0.0) ** 2, axis=1)
        active &= lb < best_f
        if not np.any(active):
            break
        f = _block_sse(V, s[:, None], tie=tie)
        n_eval += active
        upd = active & (f < best_f)
        best_f = np.where(upd, f, best_f)
        best_s = np.where(upd, s, best_s)
        k = k - 1
    best_s = np.where(pos, best_s, 1.0)
    best_f = np.where(pos, best_f, 0.0)
    if return_count:
        return best_s, best_f, n_eval
    return best_s, best_f


def block_scales(blocks, scale_mode: str, tie: str = "even"):
    """Per-block scales s (shape blocks.shape[:-1]) for a (..., b) array."""
    blocks = np.asarray(blocks, dtype=np.float64)
    lead = blocks.shape[:-1]
    b = blocks.shape[-1]
    V = blocks.reshape(-1, b)
    amax = np.abs(V).max(axis=1)
    pos = amax > 0
    am = np.where(pos, amax, 1.0)
    if scale_mode == "amax_exact":
        s = am / 6.0
    elif scale_mode == "amax_187":
        a32 = np.abs(V.astype(np.float32)).max(axis=1)
        s32 = np.where(a32 > 0, a32 / np.float32(6.0), np.float32(1.0))
        s32 = _rn_1_8_7(s32)
        s = np.where(s32 > 0, s32, np.float32(1.0)).astype(np.float64)
    elif scale_mode == "amax_e8m0":
        s = _pow2_ceil(am / 6.0)
        s = np.where(am > 6.0 * s, 2.0 * s, s)
    elif scale_mode == "amax_e8m0_ocp":
        s = np.ldexp(1.0, _pow2_floor_log2(am) - 2)
    elif scale_mode == "mse_opt_exact":
        s, _ = mse_opt_scale_blocks(V, tie=tie)
    elif scale_mode == "mse_opt_e8m0":
        s, _ = mse_opt_e8m0_blocks(V, tie=tie)
    elif scale_mode == "four_over_six":
        s6, s4 = am / 6.0, am / 4.0
        f6 = _block_sse(V, s6[:, None], tie=tie)
        f4 = _block_sse(V, s4[:, None], tie=tie)
        s = np.where(f4 < f6, s4, s6)
    else:
        raise ValueError(f"unknown scale_mode {scale_mode!r}")
    s = np.where(pos, s, 1.0) if scale_mode not in ("amax_187",) else s
    return s.reshape(lead)


def quantize_blocks(x, b: int, scale_mode: str = "amax_exact", tie: str = "even"):
    """Block-E2M1 quantize along the last axis. Returns (q, s): q on the signed grid (shape of x),
    s per block (shape x.shape[:-1] + (n//b,)). Dequantize with ``dequantize(q, s, b)``."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    if n % b:
        raise ValueError("last dimension must be divisible by b")
    blocks = x.reshape(x.shape[:-1] + (n // b, b))
    s = block_scales(blocks, scale_mode, tie=tie)
    q = e2m1_round(blocks / s[..., None], tie=tie)
    return q.reshape(x.shape), s


def dequantize(q, s, b: int):
    q = np.asarray(q, dtype=np.float64)
    n = q.shape[-1]
    return (q.reshape(q.shape[:-1] + (n // b, b)) * np.asarray(s, dtype=np.float64)[..., None]).reshape(q.shape)


# ----------------------------------------------------------------------------------------------
# pipeline + statistics
# ----------------------------------------------------------------------------------------------
def pipeline(x, b: int, scale_mode: str, rot: str = "none", signs=None, tie: str = "even",
             input_fmt: str = "fp32", fwht_round_fn=None):
    """x -> (optional RHT) -> block-E2M1 -> dequant -> (inverse RHT) -> xhat.

    rot: "none" | "full" (length-n RHT) | "blk" (size-b RHT inside each quantization block).
    input_fmt: "fp32" (cast x to binary32), "187" (round x to (1,8,7)), "fp64".
    fwht_round_fn: optional rounding applied inside the forward FWHT (e.g. rn_1_8_7) for "full"/"blk".
    Returns (x_in, xhat, info) where x_in is the format-rounded input that xhat approximates.
    """
    x = np.asarray(x, dtype=np.float64)
    if input_fmt == "fp32":
        x_in = x.astype(np.float32).astype(np.float64)
    elif input_fmt == "187":
        x_in = np.asarray(_rn_1_8_7(x), dtype=np.float64)
    elif input_fmt == "fp64":
        x_in = x
    else:
        raise ValueError(input_fmt)
    n = x_in.shape[-1]
    if rot == "none":
        y = x_in
    elif rot in ("full", "blk"):
        if signs is None:
            raise ValueError("rotation needs signs")
        z = x_in * signs
        if rot == "blk":
            z = z.reshape(z.shape[:-1] + (n // b, b))
        y = np.asarray(fwht(z, round_fn=fwht_round_fn), dtype=np.float64).reshape(x_in.shape)
    else:
        raise ValueError(rot)
    q, s = quantize_blocks(y, b, scale_mode, tie=tie)
    yhat = dequantize(q, s, b)
    if rot == "none":
        xhat = yhat
    elif rot == "full":
        xhat = irht(yhat, signs)
    else:
        xhat = irht_blockwise(yhat, signs, b)
    yb = y.reshape(y.shape[:-1] + (n // b, b))
    sat = np.abs(yb) > 6.0 * s[..., None] * (1 + 1e-15)
    info = {"q": q, "s": s, "y": y, "yhat": yhat,
            "sat_frac": float(np.mean(sat)), "zero_code_frac": float(np.mean((q == 0) & (y != 0)))}
    return x_in, xhat, info


def error_stats(x, xhat, b: int | None = None):
    """Error statistics for x -> xhat (last axis): relative MSE, max abs / rel-inf error, per-block rel."""
    x = np.asarray(x, dtype=np.float64)
    e = np.asarray(xhat, dtype=np.float64) - x
    nx2 = float(np.sum(x * x))
    out = {"rel_mse": float(np.sum(e * e)) / nx2 if nx2 > 0 else 0.0,
           "max_abs_err": float(np.max(np.abs(e))),
           "rel_inf_err": float(np.max(np.abs(e)) / np.max(np.abs(x))) if np.any(x) else 0.0,
           "snr_db": (10 * math.log10(nx2 / float(np.sum(e * e))) if np.any(e) else float("inf"))}
    if b is not None:
        n = x.shape[-1]
        xb = x.reshape(-1, b)
        eb = e.reshape(-1, b)
        den = np.sum(xb * xb, axis=1)
        blk = np.where(den > 0, np.sum(eb * eb, axis=1) / np.where(den > 0, den, 1), 0.0)
        out["block_rel_mse_max"] = float(blk.max())
        out["block_rel_mse_p99"] = float(np.percentile(blk, 99))
    return out


def run_pipeline_stats(x, b, scale_mode, rot="none", signs=None, **kw):
    x_in, xhat, info = pipeline(x, b, scale_mode, rot=rot, signs=signs, **kw)
    st = error_stats(x_in, xhat, b)
    st["sat_frac"] = info["sat_frac"]
    st["zero_code_frac"] = info["zero_code_frac"]
    return st


# ----------------------------------------------------------------------------------------------
# self check (exactness + mse-opt verification against grid search and mpmath)
# ----------------------------------------------------------------------------------------------
def _mp_mse_opt(v, dps: int = 40):
    """Independent mpmath reference: enumerate intervals with dps digits, codes taken at the interval
    midpoint by direct rounding (no incremental bookkeeping), minimise each quadratic exactly."""
    import mpmath as mp
    mp.mp.dps = dps
    a = [mp.mpf(abs(float(t))) for t in v]
    mids = [mp.mpf(t) for t in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)]
    grid = [mp.mpf(t) for t in GRID]
    bps = sorted({ai / m for ai in a if ai > 0 for m in mids})
    edges = [mp.mpf(0)] + bps + [bps[-1] * 2]
    V2 = sum(ai * ai for ai in a)

    def code(r):
        if r >= 6:
            return grid[7]
        best = min(range(8), key=lambda k: abs(r - grid[k]))
        return grid[best]

    best = (mp.inf, None)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        mid = (lo + hi) / 2
        c = [code(ai / mid) for ai in a]
        A = sum(ai * ci for ai, ci in zip(a, c))
        B = sum(ci * ci for ci in c)
        s = A / B if B > 0 else hi
        s = min(max(s, lo), hi)
        if s <= 0:
            continue
        f = V2 - 2 * s * A + s * s * B
        if f < best[0]:
            best = (f, s)
    return best[1], best[0]


def self_check(seed: int = 0, n_blocks_mp: int = 40, verbose: bool = False) -> dict:
    """Runs the exactness checks; returns a dict of maximal errors (all should be ~1e-15)."""
    rng = np.random.default_rng(seed)
    res = {}
    # 1. RHT exactness and adjointness
    errs_inv, errs_adj, errs_dense = [], [], []
    for m in range(1, 16):
        n = 1 << m
        x = rng.standard_normal(n)
        y = rng.standard_normal(n)
        d = rademacher(n, rng)
        errs_inv.append(np.max(np.abs(irht(rht(x, d), d) - x)) / np.max(np.abs(x)))
        errs_adj.append(abs(np.dot(rht(x, d), y) - np.dot(x, irht(y, d))) / (np.linalg.norm(x) * np.linalg.norm(y)))
        if m <= 10:
            from scipy.linalg import hadamard
            Hd = hadamard(n) / math.sqrt(n)
            errs_dense.append(np.max(np.abs(fwht(x) - Hd @ x)))
    res["rht_inverse_max_rel"] = float(max(errs_inv))
    res["rht_adjoint_max_rel"] = float(max(errs_adj))
    res["fwht_vs_scipy_hadamard_max_abs"] = float(max(errs_dense))
    # 2. e2m1 rounding: ties, saturation, nearest property
    r = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.5, 100.0])
    exp_even = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0])
    res["tie_even_ok"] = bool(np.array_equal(e2m1_round(r), exp_even) and np.array_equal(e2m1_round(-r), -exp_even))
    t = rng.uniform(-8, 8, 200000)
    q = e2m1_round(t)
    signed = np.concatenate([-GRID[::-1], GRID[1:]])
    dist_best = np.min(np.abs(t[:, None] - signed[None, :]), axis=1)
    inside = np.abs(t) <= 6
    res["nearest_ok"] = bool(np.allclose(np.abs(t - q)[inside], dist_best[inside], atol=0, rtol=0))
    # 3. consistency with float_formats.quantize_fp4_e2m1_block (amax_187, its tie rule)
    try:
        from float_formats import quantize_fp4_e2m1_block
    except ImportError:  # pragma: no cover
        from verify.float_formats import quantize_fp4_e2m1_block
    mism = 0
    for bsz in (16, 32):
        xx = rng.standard_normal((8, 1024)).astype(np.float32) * np.float32(3.7)
        q_ff, s_ff = quantize_fp4_e2m1_block(xx, bsz)
        q_me, s_me = quantize_blocks(xx, bsz, "amax_187", tie="float_formats")
        mism += int(np.sum(q_ff != q_me)) + int(np.sum(s_ff != s_me))
    res["float_formats_mismatches"] = mism
    # 4. mse_opt: vs dense grid search and vs mpmath (40 digits)
    worst_grid, worst_mp_f, worst_mp_s, n_s_ties = -np.inf, 0.0, 0.0, 0
    dists = [lambda k: rng.standard_normal(k), lambda k: rng.standard_t(3, k), lambda k: rng.laplace(size=k),
             lambda k: np.where(rng.random(k) < 0.2, 30.0, 1.0) * rng.standard_normal(k),
             lambda k: rng.choice(np.concatenate([-GRID, GRID]), k) * 0.37]
    for i in range(n_blocks_mp):
        bsz = 16 if i % 2 == 0 else 32
        v = dists[i % len(dists)](bsz)
        s, f = mse_opt_scale(v)
        amax = np.max(np.abs(v))
        grid_s = np.geomspace(amax / 60, 4 * amax, 20001)
        fg = _block_sse(np.broadcast_to(v, (grid_s.size, bsz)), grid_s[:, None])
        worst_grid = max(worst_grid, (f - fg.min()) / max(fg.min(), 1e-300))   # must be <= ~0
        s_mp, f_mp = _mp_mse_opt(v)
        V2 = float(np.sum(v * v))
        worst_mp_f = max(worst_mp_f, abs(f - float(f_mp)) / max(float(f_mp), 1e-14 * V2))
        if abs(s - float(s_mp)) > 1e-10 * float(s_mp):
            n_s_ties += 1   # distinct minimisers with equal f (e.g. s and s/2 when all codes <= 3)
        else:
            worst_mp_s = max(worst_mp_s, abs(s - float(s_mp)) / float(s_mp))
    res["mse_opt_minus_gridmin_rel_max"] = float(worst_grid)
    res["mse_opt_vs_mpmath_f_rel_max"] = float(worst_mp_f)
    res["mse_opt_vs_mpmath_s_rel_max"] = float(worst_mp_s)
    res["mse_opt_vs_mpmath_tied_minimisers"] = n_s_ties
    # 5. dominance: mse_opt_exact <= every other mode per block; mse_opt_e8m0 <= amax_e8m0, amax_e8m0_ocp
    V = rng.standard_t(4, (4000, 16))
    f = {mm: _block_sse(V, block_scales(V, mm)[:, None]) for mm in SCALE_MODES}
    viol = 0
    for mm in SCALE_MODES:
        viol += int(np.sum(f["mse_opt_exact"] > f[mm] * (1 + 1e-12) + 1e-300))
    viol += int(np.sum(f["mse_opt_e8m0"] > f["amax_e8m0"] * (1 + 1e-12)))
    viol += int(np.sum(f["mse_opt_e8m0"] > f["amax_e8m0_ocp"] * (1 + 1e-12)))
    res["dominance_violations"] = viol
    # brute-force check of mse_opt_e8m0 over a wide exponent window
    s_e, f_e = mse_opt_e8m0_blocks(V[:500])
    ks = np.arange(-40, 20)
    fb = np.min(np.stack([_block_sse(V[:500], np.ldexp(1.0, k)) for k in ks]), axis=0)
    res["mse_opt_e8m0_vs_brute_max_rel"] = float(np.max((f_e - fb) / fb))
    if verbose:
        for k_, v_ in res.items():
            print(f"{k_:40s} {v_}")
    return res


if __name__ == "__main__":  # pragma: no cover
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    self_check(verbose=True)
