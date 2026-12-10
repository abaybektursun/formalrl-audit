"""
Storage-rounding formats for the G1 precision budget (coord-4, claim T5).

Two storage formats for saved activations:

  "X"  exact-16bit  = (1,8,7): 1 sign, 8 exponent, 7 fraction bits.
        precision p = 8 significant bits, gap in [2^e, 2^(e+1)) is 2^(e-7).
        unit roundoff (Higham)  u = 2^-8      (max relative error of round-to-nearest is u/(1+u))
        ulp(1) = machine eps    2u = 2^-7     (what CLAUDE.md calls "u = 2^-7": sup relative
                                               error of stochastic / directed rounding)
  "Q"  quantized-8bit = E4M3: 1 sign, 4 exponent, 3 fraction bits.
        Layout chosen here (the OFP8 / "FP8-E4M3" layout of Micikevicius et al. 2022):
          exponent bias 7; exponent field 1..15 -> e = -6..8; field 0 -> subnormals (gradual
          underflow with constant gap 2^-9); no infinities; code S.1111.111 is NaN.
          smallest subnormal 2^-9 = 0.001953125, smallest normal 2^-6 = 0.015625,
          largest finite 1.75 * 2^8 = 448 (S.1111.110).  253 distinct finite values.
        u = 2^-4, ulp(1) = 2^-3.
        Overflow behaviour here: SATURATING (|x| > 448 -> +-448, also for +-inf); NaN -> NaN.
        Underflow: gradual (subnormal grid k * 2^-9, k = 0..7); RN flushes |x| <= 2^-10 to 0
        (the tie 2^-10 goes to the even neighbour 0); SR stays unbiased down to 0.
        Because the dynamic range is only 448 / 2^-9 = 2^17.8, tensors are stored with a
        per-tensor power-of-two scale (exact) chosen by `pow2_scale`.

Everything here is computed in binary64 and is exact for binary64 inputs (all grid points and
gaps are binary64-representable, the divisions are by powers of two), with one documented
exception: the thin wrappers `rn_187` / `sr_187` call the shared simulator
`verify/float_formats.py`, which first rounds its input to binary32 (see `sr187_exact_moments`
and notes/coord-4/g1_precision_budget.md, statements A1-A3, for what that does).

No side effects on import.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass

import numpy as np

try:  # package-style import
    from . import float_formats as _ff  # type: ignore
except Exception:  # pragma: no cover - script-style import
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import float_formats as _ff  # type: ignore


# --------------------------------------------------------------------------------------------
# format descriptors
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FloatFormat:
    name: str
    t: int              # number of fraction ("mantissa") bits; precision p = t + 1
    emin: int           # exponent of the smallest normal number 2^emin
    emax: int           # exponent of the top binade [2^emax, 2^(emax+1))
    max_finite: float   # largest finite magnitude
    saturate: bool      # True: |x| > max_finite -> max_finite ; False: IEEE overflow to inf

    @property
    def u(self) -> float:
        """Unit roundoff in Higham's convention, 2^-(t+1) = half the relative gap at 1."""
        return 2.0 ** -(self.t + 1)

    @property
    def ulp1(self) -> float:
        """Gap between 1 and the next number, 2^-t ("machine epsilon", = 2u)."""
        return 2.0 ** -self.t

    @property
    def min_normal(self) -> float:
        return 2.0 ** self.emin

    @property
    def min_subnormal(self) -> float:
        return 2.0 ** (self.emin - self.t)


E4M3 = FloatFormat("E4M3", t=3, emin=-6, emax=8, max_finite=448.0, saturate=True)
F187 = FloatFormat("(1,8,7)", t=7, emin=-126, emax=127,
                   max_finite=(2.0 - 2.0 ** -7) * 2.0 ** 127, saturate=False)
E4M3_BIAS = 7


# --------------------------------------------------------------------------------------------
# generic exact grid arithmetic (binary64 in, binary64 out)
# --------------------------------------------------------------------------------------------
def cell(x, fmt: FloatFormat):
    """For each x return (lo, h, p): lo = largest grid magnitude <= |x|, h = gap of the grid cell
    [lo, lo + h) containing |x|, p = (|x| - lo) / h in [0, 1).  Exact for finite binary64 x.
    (For |x| > max_finite the values describe the unbounded continuation of the grid; callers
    apply saturation.)"""
    a = np.abs(np.asarray(x, dtype=np.float64))
    fin = np.isfinite(a)
    a0 = np.where(fin, a, 0.0)
    _, e = np.frexp(a0)                      # a0 = m * 2^e with m in [0.5, 1)
    e = np.where(a0 == 0.0, fmt.emin, e - 1)
    e = np.clip(e, fmt.emin, fmt.emax)
    h = np.ldexp(1.0, (e - fmt.t).astype(np.int64))
    q = a0 / h                               # exact: h is a power of two
    k = np.floor(q)
    return k * h, h, q - k


def _finish(mag, x, fmt: FloatFormat):
    x = np.asarray(x, dtype=np.float64)
    a = np.abs(x)
    if fmt.saturate:
        mag = np.where(a > fmt.max_finite, fmt.max_finite, np.minimum(mag, fmt.max_finite))
    else:
        mag = np.where(mag > fmt.max_finite, np.inf, mag)
        mag = np.where(np.isinf(a), np.inf, mag)
    out = np.copysign(mag, x)
    return np.where(np.isnan(x), np.nan, out)


def rn_grid(x, fmt: FloatFormat):
    """Correctly rounded round-to-nearest-even of binary64 x onto the grid of `fmt`."""
    lo, h, p = cell(x, fmt)
    k = lo / h
    up = (p > 0.5) | ((p == 0.5) & (np.mod(k, 2.0) == 1.0))
    return _finish(lo + np.where(up, h, 0.0), x, fmt)


def sr_grid(x, rng: np.random.Generator, fmt: FloatFormat):
    """Stochastic rounding of binary64 x onto the grid of `fmt`: round away from zero with
    probability p = (|x| - lo)/h, independently per element.  E = x and Var = h^2 p (1-p) for
    |x| <= max_finite (exactly, up to the 2^-53 resolution of rng.random()).  For
    |x| > max_finite a saturating format returns +-max_finite deterministically (BIASED);
    a non-saturating format returns +-inf with probability p."""
    lo, h, p = cell(x, fmt)
    up = rng.random(size=np.shape(lo)) < p
    return _finish(lo + np.where(up, h, 0.0), x, fmt)


def sr_variance(x, fmt: FloatFormat):
    """Exact per-element variance h^2 p (1 - p) of sr_grid(x) (0 where saturated)."""
    lo, h, p = cell(x, fmt)
    v = h * h * p * (1.0 - p)
    if fmt.saturate:
        v = np.where(np.abs(np.asarray(x, dtype=np.float64)) > fmt.max_finite, 0.0, v)
    return v


def sr_third_moment(x, fmt: FloatFormat):
    """Exact third central moment of sr_grid(x) in the SIGNED value: sign(x) h^3 p(1-p)(1-2p)."""
    lo, h, p = cell(x, fmt)
    return np.sign(np.asarray(x, dtype=np.float64)) * h ** 3 * p * (1.0 - p) * (1.0 - 2.0 * p)


def gap(x, fmt: FloatFormat):
    """Grid gap h of the cell containing |x|."""
    return cell(x, fmt)[1]


# --------------------------------------------------------------------------------------------
# E4M3
# --------------------------------------------------------------------------------------------
def rn_e4m3(x):
    """Round-to-nearest-even to E4M3 (bias 7, subnormals, saturating at +-448). binary64 out."""
    return rn_grid(x, E4M3)


def sr_e4m3(x, rng: np.random.Generator):
    """Unbiased stochastic rounding to E4M3 for |x| <= 448 (saturating, hence biased, beyond)."""
    return sr_grid(x, rng, E4M3)


def encode_e4m3(v) -> np.ndarray:
    """Byte code (uint8: S EEEE MMM) of values that lie on the E4M3 grid. NaN -> 0x7F."""
    v = np.asarray(v, dtype=np.float64)
    a = np.abs(v)
    nan = np.isnan(v)
    a0 = np.where(nan, 0.0, a)
    if np.any(rn_e4m3(a0) != a0):
        raise ValueError("value not on the E4M3 grid")
    _, e = np.frexp(a0)
    e = e - 1
    sub = a0 < E4M3.min_normal
    field = np.where(sub, 0, e + E4M3_BIAS).astype(np.int64)
    mant = np.where(sub, a0 / E4M3.min_subnormal,
                    (a0 / np.ldexp(1.0, np.where(sub, 0, e).astype(np.int64)) - 1.0) * 8.0)
    code = (np.signbit(v).astype(np.int64) << 7) | (field << 3) | mant.astype(np.int64)
    return np.where(nan, 0x7F, code).astype(np.uint8)


def decode_e4m3(code) -> np.ndarray:
    """Value of an E4M3 byte code. 0x7F / 0xFF -> NaN."""
    c = np.asarray(code, dtype=np.int64)
    s = np.where((c >> 7) & 1, -1.0, 1.0)
    field = (c >> 3) & 0xF
    mant = (c & 7).astype(np.float64)
    val = np.where(field == 0, mant * E4M3.min_subnormal,
                   (1.0 + mant / 8.0) * np.ldexp(1.0, (field - E4M3_BIAS).astype(np.int64)))
    return np.where((field == 15) & ((c & 7) == 7), np.nan, s * val)


def pow2_scale(x, fmt: FloatFormat = E4M3) -> float:
    """Power-of-two per-tensor scale s with max|x| / s in (max_finite/2, max_finite]
    (s = 1 for an all-zero tensor).  Division/multiplication by s is exact."""
    amax = float(np.max(np.abs(x))) if np.size(x) else 0.0
    if amax == 0.0 or not math.isfinite(amax):
        return 1.0
    k = math.ceil(math.log2(amax / fmt.max_finite))
    s = math.ldexp(1.0, k)
    # guard the floating-point log2 at the boundaries
    while amax / s > fmt.max_finite:
        s *= 2.0
    while amax / (s / 2.0) <= fmt.max_finite:
        s /= 2.0
    return s


# --------------------------------------------------------------------------------------------
# (1,8,7): thin wrappers around the shared simulator, plus exact binary64 versions
# --------------------------------------------------------------------------------------------
def rn_187(x) -> np.ndarray:
    """Thin wrapper: float_formats.rn_1_8_7, returned as binary64.
    NOTE: for binary64 input this is RN(binary32(x)) -- a double rounding; see `rn_187_exact`."""
    return _ff.rn_1_8_7(np.asarray(x)).astype(np.float64)


def sr_187(x, rng: np.random.Generator) -> np.ndarray:
    """Thin wrapper: float_formats.sr_1_8_7, returned as binary64.
    E[sr_187(x)] = binary32(x) exactly (not x): bias fl32(x) - x, |bias| <= 2^-24 |x|."""
    return _ff.sr_1_8_7(np.asarray(x), rng).astype(np.float64)


def rn_187_exact(x):
    """Correctly rounded RN-even of binary64 x to (1,8,7) (IEEE overflow to inf, subnormals)."""
    return rn_grid(x, F187)


def sr_187_exact(x, rng: np.random.Generator):
    """Stochastic rounding of binary64 x to (1,8,7), unbiased for the binary64 value itself."""
    return sr_grid(x, rng, F187)


class _EnumRng:
    """Fake generator: .integers returns every value of [lo, hi) exactly once (enumeration)."""

    def integers(self, lo, hi, size=None, dtype=np.uint32):
        out = np.arange(lo, hi, dtype=dtype)
        return out.reshape(size) if size is not None else out


def sr187_enumerate(x) -> np.ndarray:
    """All 2^16 equiprobable outcomes of float_formats.sr_1_8_7 for one scalar x (binary64 array
    of length 65536), obtained by running the REAL function on an enumerating generator."""
    xs = np.full(0x10000, x)
    return _ff.sr_1_8_7(xs, _EnumRng()).astype(np.float64)


def sr187_exact_moments(x):
    """Exact (mean, variance) of float_formats.sr_1_8_7 for one scalar x, by enumeration.
    (Sums of 2^16 values with 8 significant bits each are exact in binary64 when the outcomes
    are the two neighbours lo, hi.)"""
    o = sr187_enumerate(x)
    vals, cnt = np.unique(o, return_counts=True)
    w = cnt / 65536.0
    mean = float(np.sum(vals * w))
    var = float(np.sum((vals - mean) ** 2 * w))
    return mean, var


# --------------------------------------------------------------------------------------------
# storage dispatcher used by the chain experiment
# --------------------------------------------------------------------------------------------
CHOICES = ("R", "Q", "X")   # recompute (exact) / quantized-8bit E4M3 / exact-16bit (1,8,7)


def store(x, choice: str, mode: str = "sr", rng: np.random.Generator | None = None,
          batch: int | None = None, exact187: bool = False):
    """Stored copy of activation tensor x under storage choice in {'R','Q','X'}.
    mode 'sr' (needs rng) or 'rn'.  If batch is given, returns `batch` independent SR copies
    stacked on a new leading axis (RN: broadcast view).  'Q' uses the per-tensor power-of-two
    scale pow2_scale(x)."""
    x = np.asarray(x, dtype=np.float64)
    if choice == "R":
        return x if batch is None else np.broadcast_to(x, (batch,) + x.shape)
    xb = x if (batch is None or mode == "rn") else np.broadcast_to(x, (batch,) + x.shape)
    if choice == "Q":
        s = pow2_scale(x, E4M3)
        out = (rn_e4m3(xb / s) if mode == "rn" else sr_e4m3(xb / s, rng)) * s
    elif choice == "X":
        if exact187:
            out = rn_187_exact(xb) if mode == "rn" else sr_187_exact(xb, rng)
        else:
            out = rn_187(xb) if mode == "rn" else sr_187(np.ascontiguousarray(xb), rng)
    else:
        raise ValueError(choice)
    if batch is not None and mode == "rn":
        out = np.broadcast_to(out, (batch,) + x.shape)
    return out


def store_variance(x, choice: str):
    """Exact per-element SR variance of store(x, choice, 'sr') (first two moments about x; the
    2^-24-relative binary32 pre-rounding of the 'X' wrapper is ignored here)."""
    x = np.asarray(x, dtype=np.float64)
    if choice == "R":
        return np.zeros_like(x)
    if choice == "Q":
        s = pow2_scale(x, E4M3)
        return sr_variance(x / s, E4M3) * s * s
    if choice == "X":
        return sr_variance(x, F187)
    raise ValueError(choice)


def store_gap(x, choice: str):
    """Per-element absolute grid gap h of the stored representation (0 for 'R')."""
    x = np.asarray(x, dtype=np.float64)
    if choice == "R":
        return np.zeros_like(x)
    if choice == "Q":
        s = pow2_scale(x, E4M3)
        return gap(x / s, E4M3) * s
    if choice == "X":
        return gap(x, F187)
    raise ValueError(choice)


def store_third_moment(x, choice: str):
    x = np.asarray(x, dtype=np.float64)
    if choice == "R":
        return np.zeros_like(x)
    if choice == "Q":
        s = pow2_scale(x, E4M3)
        return sr_third_moment(x / s, E4M3) * s ** 3
    if choice == "X":
        return sr_third_moment(x, F187)
    raise ValueError(choice)


FORMAT_OF = {"Q": E4M3, "X": F187}


# --------------------------------------------------------------------------------------------
# closed-form relative-error constants (statement A5 of the notes)
# --------------------------------------------------------------------------------------------
def worst_rel_err(t: int, mode: str) -> float:
    """sup |fl(x) - x| / |x| over the normal range.  RN: u/(1+u), attained at x = 1 + u.
    SR (or any directed rounding): supremum 2u = 2^-t, approached as x -> 1+ rounded up."""
    u = 2.0 ** -(t + 1)
    return u / (1.0 + u) if mode == "rn" else 2.0 * u


def msre_closed_form(t: int, dist: str, mode: str) -> float:
    """Exact mean-square RELATIVE error E[((fl(x) - x)/x)^2] for a significand m in [1,2) that is
    'uniform' (density 1) or 'benford' (log-uniform, density 1/(m ln 2)), under 'rn' or 'sr'
    (for 'sr' the expectation is over both m and the rounding draw).  Sum over the 2^t cells
    [a, b), b = a + 2^-t, of elementary integrals (derivation in the notes):
        RN/uniform : F(a; a, c) + F(b; c, b),  F(g; x) = x - 2 g ln x - g^2 / x,  c = (a+b)/2
        RN/benford : [G(a; a, c) + G(b; c, b)] / ln 2,  G(g; x) = ln x + 2g/x - g^2/(2 x^2)
        SR/uniform : (a + b) ln(b/a) - 2 (b - a)
        SR/benford : [ (b/a - a/b)/2 - ln(b/a) ] / ln 2
    Evaluated with 40-digit mpmath (the terms cancel to O(2^-3t))."""
    import mpmath as mp

    old = mp.mp.dps
    mp.mp.dps = 40
    try:
        eps = mp.mpf(2) ** -t
        tot = mp.mpf(0)
        for k in range(2 ** t):
            a = 1 + k * eps
            b = a + eps
            c = (a + b) / 2
            if mode == "rn" and dist == "uniform":
                F = lambda g, x: x - 2 * g * mp.log(x) - g * g / x
                tot += F(a, c) - F(a, a) + F(b, b) - F(b, c)
            elif mode == "rn" and dist == "benford":
                G = lambda g, x: mp.log(x) + 2 * g / x - g * g / (2 * x * x)
                tot += (G(a, c) - G(a, a) + G(b, b) - G(b, c)) / mp.log(2)
            elif mode == "sr" and dist == "uniform":
                tot += (a + b) * mp.log(b / a) - 2 * eps
            elif mode == "sr" and dist == "benford":
                tot += ((b / a - a / b) / 2 - mp.log(b / a)) / mp.log(2)
            else:
                raise ValueError((dist, mode))
        return float(tot)
    finally:
        mp.mp.dps = old


def msre_leading(t: int, dist: str, mode: str) -> float:
    """High-resolution approximation: (2^-2t / 12 or / 6) * E[m^-2],
    E[m^-2] = 1/2 (uniform), 3/(8 ln 2) (benford)."""
    em2 = 0.5 if dist == "uniform" else 3.0 / (8.0 * math.log(2.0))
    return (2.0 ** (-2 * t)) * em2 / (12.0 if mode == "rn" else 6.0)


def sample_significand(n: int, dist: str, rng: np.random.Generator) -> np.ndarray:
    """n samples of m in [1,2): 'uniform' or 'benford' (log-uniform)."""
    v = rng.random(n)
    return 1.0 + v if dist == "uniform" else np.exp2(v)


def selfcheck(n_mc: int = 200_000, seed: int = 0):
    """Fast (well under 1 s) check of statements A1-A5 of notes/coord-4/g1_precision_budget.md.
    Raises AssertionError on failure; returns measured numbers."""
    rng = np.random.default_rng(seed)
    res = {}
    # E4M3 grid
    vals = decode_e4m3(np.arange(256))
    fin = np.unique(vals[np.isfinite(vals)])
    res["e4m3_distinct_finite"] = int(fin.size)
    assert fin.size == 253 and fin.max() == 448.0 and fin[fin > 0].min() == 2.0 ** -9
    assert np.array_equal(decode_e4m3(encode_e4m3(fin)), fin)
    assert np.array_equal(rn_e4m3(np.array([449.0, -1e9, 2.0 ** -10, 0.0])), np.array([448.0, -448.0, 0.0, 0.0]))
    # sr_1_8_7: exactly unbiased on binary32 inputs (enumeration of all 2^16 noise words)
    worst = 0.0
    for x in (1.2345678, -1.2345678, 1.9999999, -3.0000002, 3e-41, -7.5e-39, 1.0 + 2.0 ** -8):
        x32 = float(np.float32(x))
        mean, var = sr187_exact_moments(x32)
        assert mean == x32, (x32, mean)
        v = float(sr_variance(x32, F187))
        assert abs(var - v) <= 1e-12 * max(v, 1e-300)
        worst = max(worst, abs(mean - x32))
    res["sr187_max_bias_float32_inputs"] = worst
    # ... and biased by exactly fl32(x) - x on binary64 inputs
    x = 1.0 + 2.0 ** -24
    mean, _ = sr187_exact_moments(x)
    res["sr187_bias_at_1_plus_2m24"] = mean - x
    assert mean - x == -(2.0 ** -24)
    # worst-case and mean-square relative errors
    for fmt in (E4M3, F187):
        xx = 1.0 + fmt.u
        assert abs(abs(rn_grid(xx, fmt) - xx) / xx - fmt.u / (1.0 + fmt.u)) < 1e-15
        m = sample_significand(n_mc, "benford", rng)
        for mode in ("rn", "sr"):
            q = rn_grid(m, fmt) if mode == "rn" else sr_grid(m, rng, fmt)
            r2 = ((q - m) / m) ** 2
            cf = msre_closed_form(fmt.t, "benford", mode)
            z = (r2.mean() - cf) / (r2.std() / np.sqrt(n_mc))
            res[f"msre_{mode}_benford_{fmt.name}"] = (cf, float(r2.mean()), float(z))
            assert abs(z) < 5.0, (fmt.name, mode, z)
            assert np.max(np.abs(q - m) / m) <= worst_rel_err(fmt.t, mode)
    return res
