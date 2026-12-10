"""
I3 oracle: exact OCP FP8 E4M3 (E4M3FN) rounding from an explicit 256-code table, block-128 scaling references,
and a binary64 / mpmath reference for the multi-array L2 norm. numpy only (mpmath only in ``l2_norm_mp``).
Importing this module has no side effects.

E4M3FN: 1 sign, 4 exponent bits (bias 7), 3 mantissa bits, no infinities; S.1111.111 is NaN.
  normal   e in 1..15: (-1)^S 2^(e-7) (1 + m/8)     (e = 15, m = 7 is NaN) -> max finite 448
  subnormal e = 0   : (-1)^S 2^(-6) (m/8)            -> min subnormal 2^-9
Conversion (OCP "satfinite"): round to nearest, ties to even code (mantissa LSB 0); |x| beyond 448 -> +-448;
NaN -> NaN. SR: round up with probability (|x| - lo)/(hi - lo) between the bracketing codes lo <= |x| <= hi.

Everything here is table/bisection based so that it is independent of the exponent-arithmetic fast path
in impl/i3_fp8_replay_and_fused_norm.py.
"""
from __future__ import annotations

import math
import numpy as np

E4M3_MAX = 448.0
E4M3_MIN_SUB = 2.0 ** -9


def e4m3_decode_table() -> np.ndarray:
    """float64 value of each of the 256 codes (index = uint8 code); NaN for 0x7F and 0xFF."""
    t = np.empty(256)
    for c in range(256):
        s, e, m = c >> 7, (c >> 3) & 0xF, c & 7
        if e == 15 and m == 7:
            v = math.nan
        elif e == 0:
            v = 2.0 ** -6 * (m / 8.0)
        else:
            v = 2.0 ** (e - 7) * (1.0 + m / 8.0)
        t[c] = -v if s else v
    return t


_TABLE = e4m3_decode_table()
_POS_CODES = np.arange(0, 0x7F)              # 0x00..0x7E: the 127 non-negative finite codes, increasing value
_POS_VALS = _TABLE[_POS_CODES]
assert np.all(np.diff(_POS_VALS) > 0)


def rn_e4m3_codes(x) -> np.ndarray:
    """Oracle RN-even (satfinite) -> uint8 codes. Negative zero maps to 0x80."""
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), E4M3_MAX)
    hi_i = np.clip(np.searchsorted(_POS_VALS, a, side="left"), 0, len(_POS_VALS) - 1)  # first value >= a
    lo_i = np.where(_POS_VALS[hi_i] == a, hi_i, np.maximum(hi_i - 1, 0))
    lo, hi = _POS_VALS[lo_i], _POS_VALS[hi_i]
    dlo, dhi = a - lo, hi - a
    pick_hi = (dhi < dlo) | ((dhi == dlo) & (hi_i != lo_i) & (_POS_CODES[hi_i] % 2 == 0))
    code = np.where(pick_hi, _POS_CODES[hi_i], _POS_CODES[lo_i]).astype(np.uint8)
    code = np.where(np.signbit(x), code | np.uint8(0x80), code).astype(np.uint8)
    return np.where(np.isnan(x), np.uint8(0x7F), code).astype(np.uint8)


def rn_e4m3(x) -> np.ndarray:
    """Oracle RN-even (satfinite) value in binary64."""
    return _TABLE[rn_e4m3_codes(x)]


def sr_e4m3_bracket(x):
    """(lo, hi, p_up) with lo <= |x| <= hi consecutive codes and p_up = (|x|-lo)/(hi-lo) (0 if on-grid);
    |x| is clipped to 448 first. SR value = sign(x) * (hi if U < p_up else lo)."""
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), E4M3_MAX)
    hi_i = np.clip(np.searchsorted(_POS_VALS, a, side="left"), 0, len(_POS_VALS) - 1)
    lo_i = np.where(_POS_VALS[hi_i] == a, hi_i, np.maximum(hi_i - 1, 0))
    lo, hi = _POS_VALS[lo_i], _POS_VALS[hi_i]
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(hi > lo, (a - lo) / (hi - lo), 0.0)
    return lo, hi, p


def sr_e4m3_expectation(x):
    """Exact E[SR(x)] and Var[SR(x)] (binary64), from the two-point law."""
    lo, hi, p = sr_e4m3_bracket(x)
    sg = np.where(np.signbit(np.asarray(x, dtype=np.float64)), -1.0, 1.0)
    return sg * (lo + p * (hi - lo)), (hi - lo) ** 2 * p * (1 - p)


def tie_and_boundary_points() -> np.ndarray:
    """All 126 midpoints between consecutive non-negative codes, their float64 neighbours, the codes themselves,
    and the saturation region, with both signs."""
    v = _POS_VALS
    mids = 0.5 * (v[1:] + v[:-1])
    pts = np.concatenate([v, mids, np.nextafter(mids, 0), np.nextafter(mids, np.inf),
                          np.nextafter(mids.astype(np.float32), np.float32(0)).astype(np.float64),
                          np.nextafter(mids.astype(np.float32), np.float32(np.inf)).astype(np.float64),
                          [448.0, 460.0, 464.0, 470.0, 480.0, 1e4, 3.0e38, 2.0 ** -10, 2.0 ** -11, 1e-30]])
    return np.concatenate([pts, -pts])


# ------------------------------------------------------------------------------------------------
# block-128 reference quantizer (binary64 oracle), scale = power of two (E8M0) or amax/448
# ------------------------------------------------------------------------------------------------
def block_scales_ref(x, block: int = 128, mode: str = "pow2"):
    """Per-(row, block) scales; the tail block of a non-divisible row is the remaining columns."""
    x = np.asarray(x, dtype=np.float64)
    N, H = x.shape
    nb = -(-H // block)
    pad = np.zeros((N, nb * block))
    pad[:, :H] = np.abs(x)
    amax = pad.reshape(N, nb, block).max(axis=2)
    if mode == "pow2":
        k = np.array([[math.ceil(math.log2(a / E4M3_MAX)) if a > 0 else 0 for a in row] for row in amax])
        k = np.where((amax > 0) & (amax > E4M3_MAX * np.ldexp(1.0, k)), k + 1, k)  # guard log2 rounding
        k = np.clip(k, -127, 127)
        return np.ldexp(1.0, k)
    if mode == "fp32":   # fl32(amax/448) rounded UP to the next binary32 if needed, so amax/s <= 448 (no saturation)
        s = np.where(amax > 0, amax.astype(np.float32) / np.float32(E4M3_MAX), np.float32(1)).astype(np.float32)
        s = np.where(s.astype(np.float64) * E4M3_MAX < amax, np.nextafter(s, np.float32(np.inf)), s)
        return s.astype(np.float64)
    raise ValueError(mode)


def quantize_ref(x, block: int = 128, mode: str = "pow2"):
    """RN quantize -> (values q on the E4M3 grid, scales s); xhat = q * s (columns broadcast per block)."""
    x = np.asarray(x, dtype=np.float64)
    N, H = x.shape
    s = block_scales_ref(x, block, mode)
    s_full = np.repeat(s, block, axis=1)[:, :H]
    return rn_e4m3(x / s_full), s


def dequantize_ref(q, s, block: int = 128):
    H = q.shape[1]
    return q * np.repeat(s, block, axis=1)[:, :H]


# ------------------------------------------------------------------------------------------------
# L2 norm references
# ------------------------------------------------------------------------------------------------
def l2_norm_ref64(arrays) -> float:
    """Overflow-safe binary64 reference (scaled by the global amax)."""
    amax = max((float(np.max(np.abs(np.asarray(a, dtype=np.float64)))) if np.size(a) else 0.0) for a in arrays)
    if amax == 0.0:
        return 0.0
    tot = sum(float(np.sum((np.asarray(a, dtype=np.float64) / amax) ** 2)) for a in arrays)
    return amax * math.sqrt(tot)


def l2_norm_mp(arrays, dps: int = 40):
    import mpmath as mp
    mp.mp.dps = dps
    s = mp.mpf(0)
    for a in arrays:
        for v in np.asarray(a, dtype=np.float64).ravel():
            s += mp.mpf(float(v)) ** 2
    return mp.sqrt(s)
