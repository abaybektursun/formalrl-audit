"""I3 drop-in: block-128 FP8-E4M3 replay compression + single-pass multi-array L2 norm / global clip.

numpy only. Two independent parts:

(a) Replay compression of an (N, H) activation boundary buffer stored in (1,8,7) or binary32:
      pack = compress(x, rounding="sr"|"rn", seed=0, scale="pow2"|"fp32");  xhat = decompress(pack)
    E4M3 = OCP E4M3FN (bias 7, max 448, subnormals down to 2^-9, satfinite). Each 128-column block of a row
    gets its own scale. Default scale = 2^k, k = min{k : amax <= 448 * 2^k} (rounded UP as in the MXFP8 recipe, never
    the OCP floor rule, which clips the block max; KILL-I3-2), stored as one E8M0 byte. x/s and q*s are exact, so xhat is
    exactly representable in (1,8,7) and binary32, and SR is exactly unbiased: E[xhat] = x for |x/s| >= 2^-17.
    The "fp32" scale fl(amax/448) is rounded UP, so it never saturates either. Neither scale dominates (KILL-I3-2):
    fp32 maps the block max exactly to 448 (about 2x lower RN error on outlier blocks), but it costs 4 B per block
    and rounds twice.
    Backward = straight-through: only the stored copy is quantized; dX never reads the buffer; dW = xhat^T dY.
    DRIFT, stated honestly (KILL-I3-1/3): the < 1e-3 claim holds ONLY IN EXPECTATION UNDER SR, where
    E[dW_hat] = dW exactly for linear consumers (O(u^2) through a recomputed nonlinearity). A single step still has
    about 3.7% RMS error on Gaussian blocks. RN error is deterministic, about 2.6% RMS, and does not average out over N
    (5.9% on a constant channel), so RN reaches < 1e-3 per step only for coherent gradients with N_eff >~ 700.
    SR is therefore the default for the backward pass-through.
    Bytes per element: 1 + 1/128 (vs 2 for (1,8,7)) = 1.984x saving; a non-divisible tail block costs one more byte.

(b) Global L2 norm of a list of arrays plus clip factor c = min(1, max_norm / (norm + eps)), with no host syncs
    and no data-dependent Python branches. Monoid on (e, q) <-> norm^2 = q * 4^e:
      leaf (one tile, a single read):  e = frexp-exponent(amax), q = tree_sum((x * 2^-e)^2)   (binary32, |x 2^-e| < 1)
      combine: (e1,q1) + (e2,q2) = (E, q1 4^(e1-E) + q2 4^(e2-E)),  E = max(e1, e2)   (power-of-two rescale only)
      identity (E_ID, 0): all-zero and empty arrays involve no division and no NaN (KILL-I3-4).
    Both sums are FIXED pairwise trees (depth d_tile = 13, d_tree = ceil log2 #tiles), so the result is bitwise
    reproducible, and |norm_hat - norm| / norm <= ((1 + d_tile + d_tree)/2 + 1) 2^-24 (notes/coord-4/i3_theory.md).
    No overflow or underflow except for terms below 2^-126 of the result. found_inf (any inf/NaN) is carried as a device
    flag; the clipped gradients are then selected to 0 instead of NaN, and the optimizer should skip the step as AMP does.
    The clip factor is returned as (mant, exp) with c = mant * 2^exp. It is exactly (1.0, 0) when no clipping occurs, so the
    unclipped path is bit-identical, and a norm beyond FLT_MAX (e.g. 4 x 2e19 squared) still clips correctly.

Tile schedule (1:1 with a tile-language kernel; the leading array axes play the role of the program grid):
  compress/decompress: program = (TILE_M rows) x (one 128-column block); SRAM = 64*128*(2+1) B + 64 B = 24.6 KiB
  ssq leaf: program = NORM_TILE contiguous elements (32 KiB of binary32); one (e, q) pair is written per program;
  one final program reduces all pairs and computes (mant, exp); a third elementwise pass applies the clip.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- constants
BLOCK = 128                     # quantization block (columns)
TILE_M = 64                     # rows per compress program (SRAM 24.6 KiB <= 192 KiB)
E4M3_MAX = 448.0                # 1.75 * 2^8
E4M3_SUB_ULP_EXP = -9           # ulp of the subnormal binade
SCALE_EXP_MIN, SCALE_EXP_MAX = -127, 127   # E8M0 range
SR_BITS = 16                    # random bits per element for SR
NORM_TILE = 8192                # elements per ssq leaf (32 KiB binary32)
E_ID = -(1 << 20)               # monoid identity exponent
# crossover guard (bytes are moved device -> pinned host -> device once each)
LINK_BYTES_PER_S = 25.0e9       # PCIe Gen4 x16 effective, pinned
HBM_BYTES_PER_S = 2.0e12        # device memory bandwidth for the codec passes
CODEC_BYTES_PER_ELEM = 6.0      # quantize reads 2 and writes 1; dequantize reads 1 and writes 2
LAUNCH_S = 5.0e-6               # per kernel launch (2 launches: compress + decompress)


def _lut() -> np.ndarray:
    c = np.arange(256)
    s, e, m = c >> 7, (c >> 3) & 15, (c & 7).astype(np.float64)
    v = np.where(e == 0, m * 2.0 ** -9, (1.0 + m / 8) * np.ldexp(1.0, e - 7))
    v = np.where((e == 15) & (m == 7), np.nan, v)
    return np.where(s == 1, -v, v).astype(np.float32)


E4M3_LUT = _lut()               # code -> binary32 value (exact)


def rn_1_8_7(x) -> np.ndarray:
    """IEEE RN-even binary32 -> (1,8,7) (returned as binary32 with the low 16 bits zero)."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32)
    r = ((b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)
    return np.where(np.isnan(x), np.float32(np.nan), r)


# ---------------------------------------------------------------- (a) E4M3 codec
def _encode(v, rounding: str, rng) -> np.ndarray:
    """|v| <= 448 (+ rounding slack) binary32 -> uint8 E4M3 code, RN-even or SR. Exponent arithmetic only."""
    a = np.abs(v)
    _, e = np.frexp(a)                                   # a in [2^(e-1), 2^e)
    ue = np.maximum(e - 4, E4M3_SUB_ULP_EXP)             # ulp exponent of a's E4M3 binade
    t = np.ldexp(a, -ue)                                 # exact, t < 16
    if rounding == "rn":
        n = np.rint(t)                                   # ties to even == even mantissa LSB
    else:
        r = rng.integers(0, 1 << SR_BITS, size=a.shape, dtype=np.uint32).astype(np.float32) * np.float32(2.0 ** -SR_BITS)
        n = np.floor(t + r)          # exact for (1,8,7) inputs and for binary32 inputs in the E4M3 normal range
    up = n >= 16                                         # carried into the next binade
    n = np.where(up, n * 0.5, n)
    ue = ue + up
    sub = n < 8                                          # only possible in the subnormal binade
    field = np.where(sub, 0, ue + 10)
    mag = np.minimum(field * 8 + np.where(sub, n, n - 8), 0x7E).astype(np.uint8)   # satfinite: 0x7E = 448
    return mag | (np.signbit(v).astype(np.uint8) << np.uint8(7))


def _scale_exp(amax):
    """k = min{k : amax <= 448 * 2^k}, exact: amax = M 2^E, 448 = 0.875 * 2^9."""
    m, e = np.frexp(amax)
    k = e - 9 + (m > 0.875)
    return np.where(amax > 0, np.clip(k, SCALE_EXP_MIN, SCALE_EXP_MAX), 0).astype(np.int8)


def _segments(H: int):
    full = (H // BLOCK) * BLOCK
    segs = [(0, full, BLOCK)] if full else []
    return segs + ([(full, H, H - full)] if H > full else [])


def compress(x, rounding: str = "sr", seed: int = 0, scale: str = "pow2") -> dict:
    """(N, H) binary32 / (1,8,7) -> {"codes": uint8 (N, H), "scale": int8 (N, nb) | float32 (N, nb)}."""
    x = np.asarray(x, dtype=np.float32)
    N, H = x.shape
    rng = np.random.default_rng(seed) if rounding == "sr" else None
    codes = np.empty((N, H), dtype=np.uint8)
    scales = []
    for lo, hi, w in _segments(H):                        # full blocks, then the ragged tail block
        v = x[:, lo:hi].reshape(N, -1, w)
        amax = np.max(np.abs(v), axis=2)
        if scale == "pow2":
            k = _scale_exp(amax)
            y = np.ldexp(v, -k[..., None].astype(np.int32))
            scales.append(k)
        else:
            s = np.where(amax > 0, amax / np.float32(E4M3_MAX), np.float32(1)).astype(np.float32)
            s = np.where(s.astype(np.float64) * E4M3_MAX < amax, np.nextafter(s, np.float32(np.inf)), s)  # RU: no saturation
            y = (v / s[..., None]).astype(np.float32)
            scales.append(s)
        codes[:, lo:hi] = _encode(y, rounding, rng).reshape(N, hi - lo)
    return {"codes": codes, "scale": np.concatenate(scales, axis=1), "H": H, "kind": scale}


def decompress(pack: dict, out: str = "fp32") -> np.ndarray:
    """Exact for pow2 scales (the result has <= 4 significant bits, so "187" output equals "fp32")."""
    codes, sc, H = pack["codes"], pack["scale"], pack["H"]
    N = codes.shape[0]
    x = np.empty((N, H), dtype=np.float32)
    j = 0
    for lo, hi, w in _segments(H):
        nb = (hi - lo) // w
        q = E4M3_LUT[codes[:, lo:hi]].reshape(N, nb, w)
        s = sc[:, j:j + nb]
        j += nb
        y = np.ldexp(q, s[..., None].astype(np.int32)) if pack["kind"] == "pow2" else q * s[..., None]
        x[:, lo:hi] = y.reshape(N, hi - lo)
    return rn_1_8_7(x) if (out == "187" and pack["kind"] != "pow2") else x   # pow2 path is already exact


def packed_bytes(N: int, H: int, scale: str = "pow2") -> int:
    nb = -(-H // BLOCK)
    return N * H + N * nb * (1 if scale == "pow2" else 4)


def compress_pays(N: int, H: int, codec_s_per_elem: float | None = None, link_bytes_per_s: float = LINK_BYTES_PER_S,
                  launches: int = 2, capacity_bound: bool = False) -> bool:
    """Crossover guard (static shapes only, no data access). True iff the time saved on the replay link exceeds the
    codec time; capacity_bound=True means memory is the binding constraint, so compress whenever bytes are saved."""
    saved = 2 * N * H - packed_bytes(N, H)
    if capacity_bound:
        return saved > 0
    per = CODEC_BYTES_PER_ELEM / HBM_BYTES_PER_S if codec_s_per_elem is None else codec_s_per_elem
    return 2.0 * saved / link_bytes_per_s > launches * LAUNCH_S + N * H * per


def save_for_replay(x, rounding: str = "sr", seed: int = 0, codec_s_per_elem: float | None = None,
                    capacity_bound: bool = False):
    """Guarded entry point: returns ("fp8", pack) or ("raw", (1,8,7) buffer), the latter bit-identical to baseline."""
    N, H = np.shape(x)
    if compress_pays(N, H, codec_s_per_elem=codec_s_per_elem, capacity_bound=capacity_bound):
        return "fp8", compress(x, rounding=rounding, seed=seed)
    return "raw", rn_1_8_7(x)


def load_for_replay(tagged) -> np.ndarray:
    tag, payload = tagged
    return decompress(payload, out="187") if tag == "fp8" else payload


# ---------------------------------------------------------------- (b) scaled sum-of-squares monoid + clip
def tree_sum(v):
    """Fixed pairwise tree along the last axis (zero-padded to a power of two): deterministic depth ceil(log2 n)."""
    n = v.shape[-1]
    d = max(0, (n - 1).bit_length())
    v = np.pad(v, [(0, 0)] * (v.ndim - 1) + [(0, (1 << d) - n)])
    for _ in range(d):
        v = v[..., 0::2] + v[..., 1::2]
    return v[..., 0]


def ssq_leaves(x, tile: int = NORM_TILE):
    """Per-tile (e, q) for one array (any shape, binary32 or (1,8,7)); the ragged last tile is zero-padded."""
    v = np.asarray(x, dtype=np.float32).reshape(-1)
    full = (v.size // tile) * tile
    t = np.concatenate([v[:full].reshape(-1, tile), np.pad(v[full:], (0, tile - (v.size - full)))[None, :]])
    t = t[: -(-v.size // tile)]                         # drop the pad row when the size is a multiple of tile
    amax = np.max(np.abs(t), axis=1, initial=0)
    _, e = np.frexp(amax)
    y = np.ldexp(t, -e[:, None])                        # exact power-of-two scaling, |y| < 1 (inf/NaN propagate)
    return np.where(amax > 0, e, E_ID).astype(np.int32), tree_sum(y * y).astype(np.float32)


def ssq_combine(e, q):
    """Reduce arrays of (e, q) partials to one (E, Q) pair (0-d arrays) with a fixed tree in the given order."""
    E = np.max(e, initial=E_ID)
    return E, tree_sum(np.ldexp(q, (2 * (e.astype(np.int64) - E)).clip(-400, 0).astype(np.int32)))


def clip_coefficient(E, Q, max_norm: float, eps: float = 1e-6):
    """c = min(1, max_norm / (sqrt(Q) 2^E + eps)) as (mant float32, exp int32), c = mant * 2^exp; (1, 0) when unclipped."""
    r = np.sqrt(np.float32(Q))
    ec = np.maximum(E, -126).astype(np.int32)                # keeps eps * 2^-ec finite in binary32
    rc = np.ldexp(r, np.clip(E - ec, -400, 0).astype(np.int32))
    m = np.float32(max_norm) / (rc + np.ldexp(np.float32(eps), -ec))
    noclip = np.ldexp(m, -ec) >= 1                         # saturates correctly to 0 / inf at the extremes
    return np.where(noclip, np.float32(1), m).astype(np.float32), np.where(noclip, 0, -ec).astype(np.int32)


def global_norm(arrays):
    """(E, Q, norm, found_inf): norm = sqrt(Q) 2^E in binary32 (inf if it exceeds FLT_MAX or the input is non-finite)."""
    parts = [ssq_leaves(a) for a in arrays]
    E, Q = ssq_combine(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
    found_inf = ~np.isfinite(Q)
    with np.errstate(over="ignore", invalid="ignore"):
        norm = np.where(Q > 0, np.ldexp(np.sqrt(Q), np.clip(E, -400, 400).astype(np.int32)), np.float32(0))
    return E, np.where(found_inf, np.float32(0), Q), np.where(found_inf, np.float32(np.inf), norm), found_inf


def clip_grads(arrays, max_norm: float, eps: float = 1e-6, out_187: bool = False):
    """Global-norm clipping of a list of arrays: one read per element for the norm, one read+write to scale.
    Returns (clipped list, norm, (mant, exp), found_inf); with found_inf every output is 0 (skip the step)."""
    E, Q, norm, found_inf = global_norm(arrays)
    mant, ex = clip_coefficient(E, Q, max_norm, eps)
    with np.errstate(invalid="ignore", over="ignore"):
        out = [np.where(found_inf, np.float32(0), np.ldexp(np.asarray(a, dtype=np.float32), ex) * mant) for a in arrays]
    return ([rn_1_8_7(o) for o in out] if out_187 else out), norm, (mant, ex), found_inf
