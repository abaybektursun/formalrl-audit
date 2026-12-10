"""G8 arena staging -- exact rounding reference for  rn_1_8_7(alpha * B)  ->  uint16 (1,8,7) words.

Pinned semantics (numpy 2.x / NEP 50, verify/float_formats.rn_1_8_7, x86-64 default MXCSR):
    D  = B.dtype in {float32, float64}
    a  = D(alpha)          R0: RN-even (float32 cast of a double alpha; |alpha| >= 2^128-2^103 -> inf)
    p  = a * B   in D      R1: IEEE RN-even, gradual underflow, overflow -> +-inf
    f  = float32(p)        R2: only for D = float64; RN-even, gradual underflow, overflow -> +-inf
    u  = bits(f); w = (u + 0x7FFF + ((u >> 16) & 1)) >> 16     R3: RN-even on the low 16 bits
    w  = 0x7FC0 if f is NaN (every sign / payload / signalling NaN -> positive quiet 0x7FC0)
For Python-float alpha, `alpha * B` == `D(alpha) * B` bit-for-bit (NEP 50). TRAP: np.float64(alpha) * B32
promotes to float64 (then R2 applies); np.float32(alpha) * B64 is float64 (exact upcast of alpha).

Public API: numpy_oracle_bits, recipe_bits, exact_bits, single_rounding_bits_f64, bits_to_f32,
            vcvtneps2bf16_bits (hardware-instruction model, NOT matching), adversarial_cases,
            double_rounding_set, main (self-check; `python verify/g8_arena_ref.py`).
"""
from __future__ import annotations
import math
import sys
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from verify.float_formats import rn_1_8_7  # noqa: E402

U32, U16, F32, F64 = np.uint32, np.uint16, np.float32, np.float64
FMT64, FMT32, FMT187 = (53, -1022, 1023), (24, -126, 127), (8, -126, 127)  # (precision, emin, emax)


def f32_from_bits(u) -> np.ndarray:
    return np.asarray(u, dtype=U32).view(F32)


def bits_to_f32(w) -> np.ndarray:
    """uint16 (1,8,7) words -> float32 (exact; the word is the high half of the binary32 pattern)."""
    return (np.asarray(w, dtype=U16).astype(U32) << U32(16)).view(F32)


# ---------------------------------------------------------------- 1. literal numpy oracle
def numpy_oracle_bits(alpha, B, product_dtype=None) -> np.ndarray:
    """Exactly what `rn_1_8_7(D(alpha) * B)` produces, as uint16 words (D = B.dtype unless overridden)."""
    B = np.asarray(B)
    D = np.dtype(product_dtype or B.dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = rn_1_8_7(D.type(alpha) * B.astype(D, copy=False))
    return (np.asarray(out, dtype=F32).view(U32) >> U32(16)).astype(U16)


# ---------------------------------------------------------------- 2. branch-free recipe (what C++ does)
def recipe_bits(alpha, B) -> np.ndarray:
    """Integer-only emulation of the recommended C++ kernel (see notes/coord-4/g8_arena_rounding.md)."""
    B = np.asarray(B)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if B.dtype == F32:
            f = F32(alpha) * B                         # float a = (float)alpha; float f = a * b;
        else:
            f = (F64(alpha) * B.astype(F64, copy=False)).astype(F32)  # double p = a*b; float f = (float)p;
    u = np.asarray(f, dtype=F32).view(U32)
    w = (u + U32(0x7FFF) + ((u >> U32(16)) & U32(1))) >> U32(16)   # unsigned wrap only for NaN
    nan = (u & U32(0x7FFFFFFF)) > U32(0x7F800000)
    return np.where(nan, U32(0x7FC0), w).astype(U16)


def vcvtneps2bf16_bits(f32) -> np.ndarray:
    """Model of AVX512_BF16 VCVTNEPS2BF16 / _mm512_cvtneps_pbh (Intel SDM): DAZ on input (denormal -> +-0),
    NaN -> quieted with sign+payload kept. DIFFERS from rn_1_8_7 on fp32 subnormals and on NaN."""
    u = np.asarray(f32, dtype=F32).view(U32)
    den = ((u & U32(0x7F800000)) == 0) & ((u & U32(0x7FFFFF)) != 0)
    u = np.where(den, u & U32(0x80000000), u)
    w = (u + U32(0x7FFF) + ((u >> U32(16)) & U32(1))) >> U32(16)
    nan = (u & U32(0x7FFFFFFF)) > U32(0x7F800000)
    return np.where(nan, (u >> U32(16)) | U32(0x40), w).astype(U16)


# ---------------------------------------------------------------- 3. exact rational model
def _round_mag(q: Fraction, fmt):
    """RN-even of q >= 0 into (p, emin, emax) with gradual underflow; None means overflow to inf."""
    p, emin, emax = fmt
    if q == 0:
        return q
    n, d = q.numerator, q.denominator
    e = n.bit_length() - d.bit_length()
    if (n << max(-e, 0)) < (d << max(e, 0)):    # ensure 2^e <= q
        e -= 1
    s = max(e, emin) - p + 1                     # quantum 2^s
    num, den = (n, d << s) if s >= 0 else (n << -s, d)
    k, r = divmod(num, den)
    if 2 * r > den or (2 * r == den and k & 1):
        k += 1
    v = Fraction(k) * (Fraction(2) ** s)
    return None if v >= Fraction(2) ** (emax + 1) else v


def _val(x):
    """float -> (sign, kind, magnitude) with kind in {'num', 'inf', 'nan'}."""
    x = float(x)
    if math.isnan(x):
        return (0, "nan", None)
    sg = 1 if math.copysign(1.0, x) < 0 else 0
    return (sg, "inf", None) if math.isinf(x) else (sg, "num", Fraction(abs(x)))


def _rnd(v, fmt):
    sg, kind, m = v
    if kind != "num":
        return v
    r = _round_mag(m, fmt)
    return (sg, "inf", None) if r is None else (sg, "num", r)


def _mul(a, b):
    if a[1] == "nan" or b[1] == "nan":
        return (0, "nan", None)
    sg = a[0] ^ b[0]
    if "inf" in (a[1], b[1]):
        zero = (a[1] == "num" and a[2] == 0) or (b[1] == "num" and b[2] == 0)
        return (0, "nan", None) if zero else (sg, "inf", None)
    return (sg, "num", a[2] * b[2])


def _encode187(v) -> int:
    sg, kind, m = v
    if kind == "nan":
        return 0x7FC0
    if kind == "inf":
        return (sg << 15) | 0x7F80
    if m == 0:
        return sg << 15
    e = m.numerator.bit_length() - m.denominator.bit_length()
    if m < Fraction(2) ** e:
        e -= 1
    if e < -126:
        k = m / Fraction(2) ** -133
        assert k.denominator == 1 and 1 <= k < 128
        return (sg << 15) | int(k)
    k = m / Fraction(2) ** (e - 7)
    assert k.denominator == 1 and 128 <= k < 256 and e <= 127
    return (sg << 15) | ((e + 127) << 7) | (int(k) - 128)


def exact_bits(alpha, B, single=False) -> np.ndarray:
    """First-principles chain R0..R3 with exact rationals (slow; for validation). single=True skips R2
    (float64 input only): the correctly rounded (1,8,7) value of fl64(alpha*b) -- what a single-rounding
    double->bf16 conversion would give."""
    B = np.asarray(B)
    fmtD = FMT32 if B.dtype == F32 else FMT64
    a = _rnd(_val(alpha), fmtD)
    out = np.empty(B.shape, dtype=U16)
    for i, b in enumerate(B.ravel()):
        v = _rnd(_mul(a, _val(b)), fmtD)
        if fmtD is FMT64 and not single:
            v = _rnd(v, FMT32)
        out.flat[i] = _encode187(_rnd(v, FMT187))
    return out


def single_rounding_bits_f64(y) -> np.ndarray:
    """Correctly rounded RN-even float64 -> (1,8,7), vectorised: round-to-odd to binary32 (24 >= 8+2 bits,
    Boldo-Melquiond) then RN-even on the low 16 bits. NaN -> 0x7FC0."""
    y = np.asarray(y, dtype=F64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f = y.astype(F32)
        u = f.view(U32).copy()
        over = np.abs(f.astype(F64)) > np.abs(y)          # RN went away from zero: step magnitude down
        u = np.where(over, u - U32(1), u)
        inexact = f32_from_bits(u).astype(F64) != y
    u = np.where(inexact & ~np.isnan(y), u | U32(1), u)   # sticky bit -> round-to-odd
    w = (u + U32(0x7FFF) + ((u >> U32(16)) & U32(1))) >> U32(16)
    return np.where(np.isnan(y), U32(0x7FC0), w).astype(U16)


# ---------------------------------------------------------------- 4. adversarial generator
def double_rounding_set(tops=range(128), signs=(0, 1)):
    """float64 probes around every (1,8,7) midpoint m of every binary32 binade (exponent field 0..254).
    Returns (y, predicted_mismatch). Mismatch (double != single rounding) iff fl32(y) = m, y != m and y lies
    on the side of the ODD (1,8,7) neighbour: (m, m+h32] if bit16(m)=0, [m-h32, m) if bit16(m)=1."""
    ys, pred = [], []
    for E in range(255):
        for t in tops:
            for sg in signs:
                m = float(f32_from_bits((sg << 31) | (E << 23) | (t << 16) | 0x8000))
                h = 2.0 ** ((E if E else 1) - 127 - 24)            # half binary32 ulp
                up = math.copysign(1.0, m)                          # direction of larger magnitude
                odd_up = (t & 1) == 0                                # odd neighbour lies above |m|
                probes = [(m, False)]
                for side in (+1, -1):
                    bad = (side == 1) == odd_up
                    e1 = math.nextafter(m, math.inf * up * side)
                    e2 = m + up * side * h
                    e3 = math.nextafter(e2, math.inf * up * side)
                    probes += [(e1, bad), (e2, bad), (e3, False)]
                for v, bad in probes:
                    ys.append(v)
                    pred.append(bad)
    return np.array(ys, dtype=F64), np.array(pred, dtype=bool)


def adversarial_cases(seed: int = 0):
    """List of (tag, alpha, B) covering every rounding regime of R0..R3, for float32 and float64 B."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _adversarial_cases(seed)


def _adversarial_cases(seed):
    rng = np.random.default_rng(seed)
    inf, nan = math.inf, math.nan
    C = []
    # (a) binary32 bit-pattern sweep: every exponent incl. subnormal/inf/NaN, ties and +-1 around ties
    E, T, L, S = np.meshgrid(np.arange(256), [0, 1, 0x3E, 0x3F, 0x40, 0x41, 0x7E, 0x7F],
                             [0, 1, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF], [0, 1], indexing="ij")
    pats = ((S << 31) | (E << 23) | (T << 16) | L).astype(np.uint64).astype(U32).ravel()
    sweep = f32_from_bits(pats)
    C.append(("f32_pattern_sweep", 1.0, sweep))
    C.append(("f64_of_f32_pattern_sweep", 1.0, sweep.astype(F64)))
    # (b) special scalars x special values
    spec32 = f32_from_bits([0, 0x80000000, 0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000, 0x7FC00000,
                            0x7F800001, 0xFFC00001, 0xFFFFFFFF, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F7F8000,
                            0x7F7F7FFF, 0x7F7F0000, 1, 0x80000001, 0x8000, 0x8001, 0x7FFF, 0x10000,
                            0x7FFFFF, 0x7F8000, 0x7F7FFF, 0x800000, 0x3F808000, 0x3F818000, 0x3F807FFF,
                            0x3F808001, 0x0C000000, 0x33800000])
    spec64 = np.concatenate([spec32.astype(F64), np.array(
        [5e-324, -5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, -1.7976931348623157e308, 1e-320,
         2.0 ** 128, 2.0 ** 128 - 2.0 ** 103, 2.0 ** 128 - 2.0 ** 103 - 2.0 ** 75, 2.0 ** 128 - 2.0 ** 104,
         2.0 ** 128 - 2.0 ** 120, 2.0 ** 128 - 2.0 ** 119, 2.0 ** 128 - 2.0 ** 119 - 2.0 ** 75,
         2.0 ** 128 - 2.0 ** 119 - 2.0 ** 103, 2.0 ** 128 - 2.0 ** 119 - 2.0 ** 103 - 2.0 ** 75, 2.0 ** -134 + 2.0 ** -160,
         2.0 ** -134 - 2.0 ** -160, 2.0 ** -150, 2.0 ** -150 + 2.0 ** -200, 1 + 2.0 ** -8 + 2.0 ** -40, 1e39,
         -1e-46], dtype=F64), np.array(
        [0x7FF0000000000001, 0xFFF8000000000000, 0xFFFFFFFFFFFFFFFF], dtype=np.uint64).view(F64)])
    alphas = [0.0, -0.0, inf, -inf, nan, 5e-324, 2.0 ** -149, 1e-45, 1e-40, 1e-300, 1e300, 1e39,
              3.4028234663852886e38, 3.4028235677973366e38, 2.0 ** 127, 1 + 2.0 ** -23, 1 + 2.0 ** -24,
              1 - 2.0 ** -25, 1 + 2.0 ** -8, 0.5, 2.0, -1.0, 1 / 3, 2.0 ** -24, 2.0 ** 24]
    for a in alphas:
        C.append((f"f32_special_alpha={a!r}", a, spec32))
        C.append((f"f64_special_alpha={a!r}", a, spec64))
    # (c) near FLT_MAX: overflow only after alpha scaling (R1 or R3 overflow)
    top = f32_from_bits(np.concatenate([0x7F7FFFFF - np.arange(0, 40, dtype=np.int64),
                                        0x7F7F8000 - np.arange(0, 40, dtype=np.int64)]).astype(U32))
    for a in [1.0, 1 + 2.0 ** -23, 1 + 2.0 ** -16, 1 + 2.0 ** -9, 1.001, 2.0, -(1 + 2.0 ** -23)]:
        C.append((f"f32_nearmax_alpha={a!r}", a, top))
        C.append((f"f64_nearmax_alpha={a!r}", a, top.astype(F64)))
    # (d) subnormal boundaries reached through alpha scaling (R1 ties at 2^-150 etc.)
    sub = f32_from_bits(np.concatenate([np.arange(1, 40), 0x8000 + np.arange(-20, 20), 0x7FFFFF - np.arange(20),
                                        0x800000 + np.arange(20), 0x1000000 + np.arange(0, 0x40000, 0x8000)]))
    for a in [0.5, 0.75, 2.0 ** -8, 2.0 ** -16, 2.0 ** -24, 1.5, 3.0, 2.0 ** 8, 1 - 2.0 ** -24]:
        C.append((f"f32_subnormal_alpha={a!r}", a, sub))
        C.append((f"f64_subnormal_alpha={a!r}", a, sub.astype(F64)))
    # (e) float64 double-rounding probes (around every (1,8,7) midpoint), plus exact power-of-two rescalings
    y, _ = double_rounding_set(tops=(0, 1, 2, 63, 64, 126, 127))
    for a in [1.0, 2.0 ** -20, 2.0 ** 20, -0.125]:
        C.append((f"f64_double_rounding_alpha={a!r}", a, y))
    # (f) product-rounding lands in the double-rounding window (alpha not a power of two)
    al = 1 + rng.random()
    C.append(("f64_dr_via_product", al, (y / al).astype(F64)))
    # (g) float32 product rounding hits a (1,8,7) tie: (1+2^-23)*(1+2^-8-2^-23) -> 1+2^-8 (tie) -> 1.0
    b = f32_from_bits(0x3F808000 + np.arange(-8, 8)).astype(F32) * F32(1)
    C.append(("f32_product_tie", 1 + 2.0 ** -23, b))
    # (h) random log-uniform, both signs, full binary32 range incl. subnormals
    mag = np.exp(rng.uniform(np.log(1e-45), np.log(3.4e38), 4000))
    r32 = (mag * rng.choice([-1.0, 1.0], 4000)).astype(F32)
    r64 = np.exp(rng.uniform(np.log(1e-46), np.log(4e38), 4000)) * rng.choice([-1.0, 1.0], 4000)
    for a in [1.0, -0.7071067811865476, 3.0000001, 1e-20, 1e20]:
        C.append((f"f32_random_alpha={a!r}", a, r32))
        C.append((f"f64_random_alpha={a!r}", a, r64))
    return C


# ---------------------------------------------------------------- 4b. coalesced arena reference
ARENA_ALIGN_ELEMS = 32  # 64 bytes of uint16


def product_dtype(B, alpha, promote: str = "input") -> np.dtype:
    """'input': D = B.dtype (the G8 spec). 'numpy': D = dtype of the literal `B * alpha` under NEP 50, which
    differs from 'input' only for STRONG numpy scalars on float32 B (np.float64 / np.int32 / np.int64 alpha
    give float64). Anything other than float32/float64 (e.g. np.longdouble alpha -> float128) is rejected."""
    B = np.asarray(B)
    if promote == "input":
        D = B.dtype
    elif promote == "numpy":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            D = (np.zeros(1, B.dtype) * alpha).dtype
    else:
        raise ValueError(promote)
    if D not in (np.dtype(F32), np.dtype(F64)):
        raise TypeError(f"unsupported product dtype {D} (B {B.dtype}, alpha {type(alpha).__name__})")
    return np.dtype(D)


def arena_offsets(sizes) -> np.ndarray:
    """int64 offsets[0..K] in ELEMENTS: offsets[0] = 0, offsets[k+1] = offsets[k] + ceil32(n_k)."""
    n = np.asarray(list(sizes), dtype=np.int64)
    pad = (n + ARENA_ALIGN_ELEMS - 1) // ARENA_ALIGN_ELEMS * ARENA_ALIGN_ELEMS
    return np.concatenate([[0], np.cumsum(pad)]).astype(np.int64)


def aligned_empty_u16(n: int, align_bytes: int = 64) -> np.ndarray:
    raw = np.empty(n * 2 + align_bytes, dtype=np.uint8)
    off = (-raw.ctypes.data) % align_bytes
    return raw[off:off + n * 2 + 2].view(U16)[:n]   # +2: numpy keeps the base pointer for 0-size slices


def arena_ref(Bs, alphas, promote: str = "input"):
    """Reference coalesced arena: segment k = rn_1_8_7(D_k(alpha_k) * C-order-ravel(B_k)) as uint16 words at
    offsets[k], padding words 0x0000. Returns (arena uint16 (64-B aligned base), offsets int64[K+1])."""
    Bs = [np.asarray(B) for B in Bs]
    if len(Bs) != len(alphas):
        raise ValueError("len(Bs) != len(alphas)")
    for B in Bs:
        if B.dtype not in (np.dtype(F32), np.dtype(F64)):
            raise TypeError(f"B dtype {B.dtype} not float32/float64")
    off = arena_offsets(B.size for B in Bs)
    arena = aligned_empty_u16(int(off[-1]))
    arena[:] = 0
    for k, (B, a) in enumerate(zip(Bs, alphas)):
        D = product_dtype(B, a, promote)
        arena[off[k]:off[k] + B.size] = numpy_oracle_bits(a, np.ascontiguousarray(B).ravel(), product_dtype=D)
    return arena, off


def adversarial_arena_cases(seed: int = 0):
    """List of (tag, Bs, alphas): every scalar adversarial case as one multi-array call (mixed dtypes,
    sizes not divisible by 32), non-contiguous / Fortran / negative-stride / 0-size / 1-element views,
    production low-rank shapes, and alpha scalar types {float, int, np.float32, np.float64, np.int64}."""
    rng = np.random.default_rng(seed)
    out = []
    sc = adversarial_cases(seed)
    out.append(("all_scalar_cases_one_arena", [B for _, _, B in sc], [a for _, a, _ in sc]))
    base32 = rng.standard_normal((257, 66)).astype(F32) * F32(3e3)
    base64 = rng.standard_normal((130, 97)) * 1e-3
    views = [base32[::3, 1::5], base32.T, np.asfortranarray(base32[:33, :31]), base32[::-1, ::-2],
             base32[:0], base32[:1, :1], base64[1::2, ::-3], base64.T[::-1], base64[:0, :5],
             np.float32(7.5) * np.ones(31, F32), np.ones(33, F64), np.ones(32, F32), np.ones(4097, F64)]
    alph = [0.37, 3, F32(-1.25), F64(2.0 ** -20), 1e-40, 1e39, -0.0, math.nan, math.inf, 1 / 3, 5e-324,
            np.float64(0.7071067811865476), 2.0 ** 100]
    out.append(("views_and_scalar_types", views, alph))
    shapes = [(4096, 8), (2880, 4), (2048, 16), (6656, 2), (8, 4096), (2, 2880)]
    Bs = [(rng.standard_normal(s) / np.sqrt(s[0])).astype(F32 if i % 2 else F64) for i, s in enumerate(shapes)]
    out.append(("production_lowrank_factors", Bs, [float(x) for x in rng.uniform(-4, 4, len(Bs))]))
    out.append(("empty_list", [], []))
    out.append(("all_empty", [np.zeros(0, F32), np.zeros((0, 3), F64)], [1.0, 2.0]))
    return out


# ---------------------------------------------------------------- 5. self-check
def main(exact: bool = True) -> int:
    fails = 0
    n_tot = n_exact = 0
    n_dr = n_dr64 = 0
    for tag, a, B in adversarial_cases():
        o, r = numpy_oracle_bits(a, B), recipe_bits(a, B)
        bad = int(np.sum(o != r))
        if exact:
            e = exact_bits(a, B)
            bad += int(np.sum(o != e))
            n_exact += B.size
        n_tot += B.size
        if B.dtype == F64:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                yp = F64(a) * B
            n_dr += int(np.sum(single_rounding_bits_f64(yp) != o))
            n_dr64 += B.size
        if bad:
            fails += 1
            print("MISMATCH", tag, bad)
    print(f"oracle == recipe{' == exact' if exact else ''}: {n_tot} elements"
          f" ({n_exact} through the exact rational chain), failing cases: {fails}")
    print(f"float64 elements where single rounding != numpy double rounding: {n_dr} of {n_dr64}")
    # full midpoint census: predicted mismatch set == actual, every binade, every midpoint, both signs
    y, pred = double_rounding_set()
    act = single_rounding_bits_f64(y) != numpy_oracle_bits(1.0, y)
    ok = np.array_equal(act, pred)
    sub = y[::97]
    ok_sr = np.array_equal(single_rounding_bits_f64(sub), exact_bits(1.0, sub, single=True)) if exact else True
    print(f"midpoint census: {y.size} probes, {int(pred.sum())} predicted mismatches, prediction exact: {ok};"
          f" vectorised single rounding == exact on {sub.size} probes: {ok_sr}")
    print("=> per normal binary32 binade and sign: 128 midpoints x 2^28 doubles = 2^35 of 2^52 doubles (2^-17)")
    # Monte-Carlo rate in [1,2)
    rng = np.random.default_rng(1)
    yr = 1.0 + rng.random(1 << 23)
    k = int(np.sum(single_rounding_bits_f64(yr) != numpy_oracle_bits(1.0, yr)))
    print(f"MC: {k} mismatches in 2^23 uniform doubles in [1,2) (expected 2^23 * 2^-17 = 64)")
    # naive-variant mismatch counts on the adversarial set (what NOT to do in C++)
    v1 = v2 = n32 = 0
    for tag, a, B in adversarial_cases():
        if B.dtype != F32:
            continue
        o = numpy_oracle_bits(a, B)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            v1 += int(np.sum(vcvtneps2bf16_bits(F32(a) * B) != o))
            v2 += int(np.sum(single_rounding_bits_f64(F64(a) * B.astype(F64)) != o))
        n32 += B.size
    print(f"float32 adversarial elements {n32}: VCVTNEPS2BF16 mismatches {v1};"
          f" double alpha (no float cast) + single rounding mismatches {v2}")
    # arena: segment bits == per-array recipe, padding zero, offsets 32-element aligned, base 64-B aligned
    arena_bad = 0
    for tag, Bs, al in adversarial_arena_cases():
        for promote in ("input", "numpy"):
            ar, off = arena_ref(Bs, al, promote)
            good = ar.ctypes.data % 64 == 0 and np.all(off % ARENA_ALIGN_ELEMS == 0) and off.size == len(Bs) + 1
            mask = np.ones(ar.size, bool)
            for k, (B, a) in enumerate(zip(Bs, al)):
                seg = np.ascontiguousarray(B).ravel().astype(product_dtype(B, a, promote))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    aa = product_dtype(B, a, promote).type(a) if promote == "numpy" else a
                good &= np.array_equal(ar[off[k]:off[k] + seg.size], recipe_bits(aa, seg))
                mask[off[k]:off[k] + seg.size] = False
            good &= not np.any(ar[mask])
            if not good:
                arena_bad += 1
                print("ARENA MISMATCH", tag, promote)
    print(f"arena_ref == per-array recipe on {len(adversarial_arena_cases())} multi-array cases x 2 promote modes:"
          f" failures {arena_bad}")
    return 1 if (fails or not ok or not ok_sr or arena_bad) else 0


if __name__ == "__main__":
    sys.exit(main(exact="--fast" not in sys.argv))
