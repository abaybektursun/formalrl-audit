"""H10 drop-in: counter-based stochastic rounding (SR) to (1,8,7), keyed by (seed, row id, depth, column, stream).

Replaces THM-H3's position-keyed SR (noise drawn by array position) so that THM-H9's row compaction, resharding,
batch-size changes and row permutations leave every stored bit unchanged: the noise of element (row r, column c)
at depth l of tensor `stream` is a pure function of (seed, r, l, c, stream), never of where the row sits.  Depth
and stream are in the key so that no rounding event ever reuses noise (fresh randomness per event, THM-H10 Thm 2).

mixer="philox" (default): Philox-4x32-10 (Salmon, Moraes, Dror, Shaw, SC'11), key = (seed lo32, seed hi32),
counter = (column block, row id, depth, stream).  One call gives 128 bits = 8 lanes of 16 bits (kbits <= 16) or
4 lanes of 32 bits (16 < kbits <= 32); lane j of block b is column L*b + j.  Injective for row, depth, stream
< 2^32 and col < 2^32 L.
mixer="splitmix1": one SplitMix64 finalizer per 64-bit word at golden-ratio stride over an injective packed key,
h = fmix64(pack * G + fmix64(seed * G + G)), pack = row << 32 | (depth << 3 | stream) << 16 | col // L, 4 lanes
of 16 bits (kbits <= 16) or 2 of 32; injective for row < 2^32, depth < 2^13, stream < 8, col < 2^16 L.
(fmix64 on a unit-stride counter fails PractRand at 512 KiB; the G stride makes each column run a SplitMix64 stream.)
Key ranges are validated once per call (host side, before the tile loop); out-of-range keys raise ValueError.
Rounding (fp32 input, d = 16 dropped bits): out = (bits + (r >> (kbits - 16))) & 0xFFFF0000, i.e. round the
magnitude up iff r_16 >= 2^16 - f, f = dropped bits:  P(up) = f / 2^16 exactly, for kbits >= 16 (Thm 1).
fp64 input (d = 45): one exact rounding on the (1,8,7) grid, P(up) = floor(2^k t) / 2^k, t = dropped fraction;
bias = -sign(x) gap (t - floor(2^k t) 2^-k) in (-2^-k gap, 0], zero iff 2^k t is an integer.
Non-finite inputs: Inf kept, NaN -> quiet NaN.  Finite |x| above max (1,8,7) = 0x7F7F rounds to Inf w.p. t.
Tile schedule: static grid (ceil(n / BLOCK_M), ceil(H / BLOCK_N)); per tile the fp32 input (64 KiB) and uint16
output (32 KiB) at 128 x 128 -- 96 KiB <= 192 KiB; keys are per-launch scalars in registers; zero extra HBM bytes
(no stored RNG state, no noise tensor).  No data-dependent branches: selects only.
"""
import numpy as np

BLOCK_M, BLOCK_N = 128, 128
U32, U64 = np.uint32, np.uint64
M32 = U64(0xFFFFFFFF)
PHILOX_M = (U64(0xD2511F53), U64(0xCD9E8D57))          # round multipliers
PHILOX_W = (0x9E3779B9, 0xBB67AE85)                    # Weyl key bumps
GOLDEN = U64(0x9E3779B97F4A7C15)
STREAMS = dict(block_hidden=0, block_out=1, tape_W=2, tape_Z=3, tape_F=4)   # one id per rounded tensor per depth
# exclusive upper limits (row, depth, stream, col-block) per mixer: the key map is injective inside them
LIMITS = dict(philox=(2 ** 32, 2 ** 32, 2 ** 32, 2 ** 32), splitmix1=(2 ** 32, 2 ** 13, 8, 2 ** 16))


def sram_bytes(bm=BLOCK_M, bn=BLOCK_N):
    """fp32 input tile + uint16 output tile (noise and counters live in registers)."""
    return bm * bn * (4 + 2)


assert sram_bytes() <= 192 * 1024


def _u64(v):
    return np.asarray(v).astype(U64)


def philox4x32(c0, c1, c2, c3, k0, k1, rounds=10):
    """Philox-4x32-R on broadcastable uint32-valued counters / keys; returns 4 uint32 arrays (Random123 layout).
    32x32 -> 64-bit products are exact in uint64 (hi = p >> 32, lo = p & 0xFFFFFFFF)."""
    c = [_u64(v) & M32 for v in (c0, c1, c2, c3)]
    k = [_u64(k0) & M32, _u64(k1) & M32]
    for i in range(rounds):                            # static unrolled loop in hardware
        if i:
            k = [(k[0] + U64(PHILOX_W[0])) & M32, (k[1] + U64(PHILOX_W[1])) & M32]
        p0, p1 = PHILOX_M[0] * c[0], PHILOX_M[1] * c[2]
        c = [(p1 >> U64(32)) ^ c[1] ^ k[0], p1 & M32, (p0 >> U64(32)) ^ c[3] ^ k[1], p0 & M32]
    return [v.astype(U32) for v in c]


def fmix64(z):
    """SplitMix64 / Stafford Mix13 finalizer (bijection on 2^64)."""
    z = (z ^ (z >> U64(30))) * U64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> U64(27))) * U64(0x94D049BB133111EB)
    return z ^ (z >> U64(31))


def _lanes(kbits, mixer):
    if not 1 <= kbits <= 32 or mixer not in LIMITS:
        raise ValueError(f"kbits in 1..32 and mixer in {list(LIMITS)} required")
    return (8 if kbits <= 16 else 4) if mixer == "philox" else (4 if kbits <= 16 else 2)


def check_keys(row, depth, stream, col_hi, kbits=16, mixer="philox"):
    """Raise ValueError unless every key field is inside LIMITS[mixer] (one host-side check per launch)."""
    L, lim = _lanes(kbits, mixer), LIMITS[mixer]
    for name, v, hi in (("row", row, lim[0]), ("depth", depth, lim[1]), ("stream", stream, lim[2])):
        v = np.asarray(v)
        if v.size and (v.min() < 0 or v.max() >= hi):
            raise ValueError(f"{name} outside [0, {hi}) for mixer={mixer}: key map would not be injective")
    if col_hi // L >= lim[3]:
        raise ValueError(f"column {col_hi} >= {lim[3] * L} for mixer={mixer}")


def _words(seed, row, depth, stream, blk, mixer):
    """Raw generator words for broadcast (seed, row, depth, stream, column block): list of uint32 (philox, 4 words)
    or one uint64 (splitmix1)."""
    seed = _u64(seed)
    if mixer == "philox":
        return philox4x32(blk, row, depth, stream, seed & M32, seed >> U64(32))
    with np.errstate(over="ignore"):
        pack = (_u64(row) << U64(32)) | (((_u64(depth) << U64(3)) | _u64(stream)) << U64(16)) | _u64(blk)
        return [fmix64(pack * GOLDEN + fmix64(seed * GOLDEN + GOLDEN))]


def _split(words, kbits, mixer):
    """Stack the lanes of each generator call on a new last axis, lane j = column L*b + j; returns (lanes, lane bits)."""
    if mixer == "philox":
        w = np.stack(words, -1)
        if kbits <= 16:
            return np.stack([w & U32(0xFFFF), w >> U32(16)], -1).reshape(w.shape[:-1] + (8,)), 16
        return w, 32
    lw = 16 if kbits <= 16 else 32
    sh = U64(lw) * np.arange(64 // lw, dtype=U64)
    return ((words[0][..., None] >> sh) & U64((1 << lw) - 1)).astype(U32), lw


def keyed_noise(seed, row, depth, col, stream=0, kbits=16, mixer="philox"):
    """Pointwise noise: kbits uniform bits for broadcast arrays (seed, row, depth, col) -- the port specification;
    keyed_bits evaluates the same values one generator call per column block."""
    L = _lanes(kbits, mixer)
    col = np.asarray(col, np.int64)
    check_keys(row, depth, stream, int(np.max(col, initial=0)), kbits, mixer)
    lanes, lw = _split(_words(seed, row, depth, stream, col // L, mixer), kbits, mixer)
    pick = np.take_along_axis(lanes, np.broadcast_to(col % L, lanes.shape[:-1])[..., None], -1)[..., 0]
    return pick >> U32(lw - kbits)


def keyed_bits(seed, row_ids, depth, c0, width, stream=0, kbits=16, mixer="philox"):
    """(m, width) uint32 noise, kbits uniform bits per element, for rows row_ids (m,), absolute columns
    c0 .. c0 + width - 1, depth (scalar or (m,)).  Only whole generator blocks covering the columns are evaluated."""
    L = _lanes(kbits, mixer)
    check_keys([], depth if np.ndim(depth) == 0 else [], stream, c0 + width - 1, kbits, mixer)  # launch scalars only
    rid, dep = _u64(row_ids).reshape(-1, 1), _u64(np.broadcast_to(depth, np.shape(row_ids))).reshape(-1, 1)
    b0 = c0 // L
    blk = (b0 + np.arange((c0 + width - 1) // L - b0 + 1, dtype=np.int64))[None]
    lanes, lw = _split(_words(int(seed), rid, dep, stream, blk, mixer), kbits, mixer)     # (m, nb, L)
    off = c0 - b0 * L
    return lanes.reshape(len(rid), -1)[:, off:off + width] >> U32(lw - kbits)               # top kbits of lane


def round_with_noise(x, r, kbits=16):
    """SR to (1,8,7) with given kbits-bit integer noise r (broadcastable).  Returns float32 (1,8,7) values."""
    x = np.asarray(x)
    if x.dtype != np.float64:
        b = np.asarray(x, np.float32).view(U32)
        r = np.asarray(r).astype(U32)
        add = (r << U32(16 - kbits)) if kbits <= 16 else (r >> U32(kbits - 16))
        fin = (b & U32(0x7F800000)) != U32(0x7F800000)
        nan = (~fin) & ((b & U32(0x007FFFFF)) != 0)
        return np.where(fin, (b + add) & U32(0xFFFF0000),
                        (b & U32(0xFFFF0000)) | (nan * U32(0x00400000))).astype(U32).view(np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        ax = np.abs(x)
        gap = np.ldexp(1.0, np.maximum(np.frexp(ax)[1] - 1, -126) - 7)   # (1,8,7) spacing at |x| (subnormals 2^-133)
        y = ax / gap                                                      # exact (power-of-two scaling)
        fl = np.floor(y)
        t = y - fl                                                        # exact dropped fraction in [0, 1)
        up = (np.floor(np.ldexp(t, kbits)) + np.asarray(r, np.float64)) >= 2.0 ** kbits
        return np.copysign((fl + up) * gap, x).astype(np.float32)        # exact cast (or Inf on overflow)


def keyed_sr_1_8_7(x, seed, row_ids, depth, col_offset=0, kbits=16, stream=0, out="f32", mixer="philox",
                   block_m=BLOCK_M, block_n=BLOCK_N):
    """Keyed SR of x (n, H) or (n,) to (1,8,7).  row_ids (n,) GLOBAL row ids (< 2^32), depth scalar or (n,),
    col_offset = absolute index of column 0 (tensor-parallel shards pass their offset), stream = tensor id at
    this depth (distinct tensors MUST use distinct streams), seed = per-step key (fold the step in: reusing a
    seed across steps reuses noise).  out="f32": float32 (1,8,7) values; out="u16": the uint16 bit patterns."""
    x = np.asarray(x)
    shp = x.shape
    x2 = x.reshape(shp[0], -1) if x.ndim != 1 else x[:, None]
    if x2.dtype not in (np.float32, np.float64):
        x2 = x2.astype(np.float32 if x2.dtype == np.float16 else np.float64)
    n, H = x2.shape
    rid = np.asarray(row_ids).reshape(n)
    dep = np.broadcast_to(np.asarray(depth), (n,))
    check_keys(rid, dep, stream, col_offset + H - 1, kbits, mixer)
    res = np.empty((n, H), np.uint16 if out == "u16" else np.float32)
    for m0 in range(0, n, block_m):                     # static 2-D grid; every tile does identical work
        for n0 in range(0, H, block_n):
            xt = x2[m0:m0 + block_m, n0:n0 + block_n]
            r = keyed_bits(seed, rid[m0:m0 + block_m], dep[m0:m0 + block_m], col_offset + n0, xt.shape[1],
                           stream, kbits, mixer)
            y = round_with_noise(xt, r, kbits)
            res[m0:m0 + block_m, n0:n0 + block_n] = (y.view(U32) >> U32(16)).astype(np.uint16) if out == "u16" else y
    return res.reshape(shp)


def u16_to_f32(h):
    """(1,8,7) uint16 bit patterns -> float32 values (exact)."""
    return (np.asarray(h, np.uint16).astype(U32) << U32(16)).view(np.float32)


def exact_bias(x, kbits=16):
    """E[keyed SR(x)] - x over the noise, exactly (binary64): -sign(x) gap (t - floor(2^k t) 2^-k).
    Zero for fp32 inputs when kbits >= 16 (d = 16 dropped bits fit in k)."""
    x = np.asarray(x)
    xd = x.astype(np.float64)
    ax = np.abs(xd)
    gap = np.ldexp(1.0, np.maximum(np.frexp(ax)[1] - 1, -126) - 7)
    t = ax / gap - np.floor(ax / gap)
    if x.dtype != np.float64:                          # fp32: probability f >> (16 - k) / 2^k for k < 16, f/2^16 else
        tq = np.floor(np.ldexp(t, min(kbits, 16))) / 2.0 ** min(kbits, 16)
    else:
        tq = np.floor(np.ldexp(t, kbits)) / 2.0 ** kbits
    return -np.sign(xd) * gap * (t - tq)


def alu_ops_per_element(kbits=16, mixer="philox"):
    """32-bit integer ops per element on a SIMT core (keys per launch are uniform registers, amortised to 0):
    Philox round = 2 mul.lo + 2 mul.hi + 4 xor = 8, 10 rounds per call.  splitmix1 word: pack 2 + mul64 by G 4 +
    add64 2 + fmix64 (2 mul64 x 4 + 3 xorshift64 x 3) 17 = 25.  Per element: lane extract 1, round add + and 2,
    finite select 3, column-block counter 1."""
    L = _lanes(kbits, mixer)
    return (80 if mixer == "philox" else 25) / L + 7
