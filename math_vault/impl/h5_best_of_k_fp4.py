"""H5: best-of-K block FP4 encoding with per-block selectors over rotation x grid x scale rule.

Candidate "t/s": t in TRANSFORMS = none | rhtk = H_b Dk (orthonormal size-b Sylvester Hadamard, fixed sign
pattern Dk); s in SCALES = a6 (amax/6) | a4 (amax/4) | e8 (2^ceil(log2(amax/6)), E8M0 rounded UP: never
saturates) on the E2M1 grid, or i6 | i4 = the IF4 INT4 grid {0..7}*6/7 at amax/6 | amax/4 (arXiv 2603.28765).
The encoder evaluates every candidate on each block AFTER rounding the scale to its stored format and keeps
the smallest squared error (strict '<': the first listed candidate wins ties). Hence, per block and per
tensor, the result is never worse than ANY member: keep "none/a6" in the set to be never worse than plain
amax, FOUR_OVER_SIX to be never worse than four-over-six, IF4 to be never worse than IF4.
Side bits (KILL-H5-4): the decoder needs only (transform, grid); the scale rule is implied by the stored scale
value, so a block costs side_bits(cands) = ceil(log2 #distinct (t, grid)) bits, not ceil(log2 K).
TWO_BIT = {none, rht1} x {FP, INT} x {6, 4} is the 2-bit choice for weight-only / KV paths; W4A4 tensor-core
GEMMs use IF4_46 (1 bit) because a rotated weight block forces a rotated copy of the activation block.
Each Di ^ Dj is a bent (b=16) / plateaued (b=32) mask, so the rotations are maximally incoherent:
H Dj = (H diag(di dj) H) H Di, every entry of the middle matrix of size 1/sqrt(b) (b=16) or in {0, 1/4} (b=32).
Layout: codes uint8 per element (bit 3 = sign, bits 0..2 = grid index; pack 2 per byte); scales float64 per
block, scale_fmt "fp64" (store fp32) | "187" (2-byte (1,8,7)) | "e4m3" (4 significant bits as NVFP4; range by
the fp32 tensor scale); selectors uint8 per block (candidate index; store its side_bits-bit class).
Arithmetic is binary64; E2M1 candidates are bit-identical to verify/h2_hadamard_e2m1_ref.py op by op.
Tiles: TILE_BLOCKS blocks per tile; no data-dependent branch inside the tile loops (np.where selects).
Per-tile working set in a fp32 kernel: 4*T*b*(1+#rotations) + 2*T*b + 24*T bytes
  = 150 KiB at T=256, b=32, 3 rotations (<= 192 KiB); 75 KiB at b=16.
"""
from __future__ import annotations

import math
import numpy as np

GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])      # E2M1 magnitudes, index = E2M1 bits
GRIDS = np.stack((GRID, np.arange(8) * (6.0 / 7.0)))           # [E2M1, INT4 * 6/7]; both top out at 6
MIDS = 0.5 * (GRIDS[:, 1:] + GRIDS[:, :-1])                    # rounding thresholds (ties -> even index)
TRANSFORMS = ("none", "rht1", "rht2", "rht3")
SCALES = ("a6", "a4", "e8", "i6", "i4")
RULE, GRID_OF = (0, 1, 2, 0, 1), (0, 0, 0, 1, 1)               # per scale token: scale rule, grid
ALL_CANDIDATES = tuple(f"{t}/{s}" for t in TRANSFORMS[:3] for s in SCALES[:3])  # the 9 of the spec
EXT8 = tuple(f"{t}/{s}" for t in TRANSFORMS for s in ("a6", "a4"))              # 4 MUB x 4/6, 2 side bits
FOUR_OVER_SIX = ("none/a6", "none/a4")
PLAIN_AMAX = ("none/a6",)
IF4 = ("none/a6", "none/i6")
IF4_46 = ("none/a6", "none/a4", "none/i6", "none/i4")                           # IF4 + four-over-six, 1 bit
ROT1_46 = ("none/a6", "none/a4", "rht1/a6", "rht1/a4")                          # rotation flag + 4/6, 1 bit
TWO_BIT = tuple(f"{t}/{s}" for t in ("none", "rht1") for s in ("a6", "a4", "i6", "i4"))
THREE_BIT = tuple(f"{t}/{s}" for t in TRANSFORMS for s in ("a6", "a4", "i6", "i4"))
TILE_BLOCKS = 256
# fixed sign masks (bit i set -> d_i = -1). Every pairwise XOR is bent (b = 16, all |Walsh| = 4) or
# plateaued (b = 32, |Walsh| in {0, 8}), the minimum possible maximal Walsh coefficient.
SIGN_MASKS = {16: (0xF8EA, 0x8062, 0x1AA2), 32: (0xD67A0413, 0xAEF27C9B, 0x3432E65B)}

# Measured by benchmarks/h5_best_of_k/run_bench.py if4_compare (n = 4096, 64 seeds, fp64 scale):
# (subset, Gaussian relMSE / four-over-six, worst ratio over gaussian/t3/t5/laplace/outlier_channels).
# Every subset contains four-over-six, so it is never worse than plain amax or four-over-six.
PARETO = {
    16: [(FOUR_OVER_SIX, 1.0, 1.0), (IF4_46, 0.781, 0.941), (ROT1_46, 0.825, 0.907),
         (TWO_BIT, 0.655, 0.679), (EXT8, 0.692, 0.856), (THREE_BIT, 0.561, 0.569)],
    32: [(FOUR_OVER_SIX, 1.0, 1.0), (IF4_46, 0.850, 0.975), (ROT1_46, 0.876, 0.876),
         (TWO_BIT, 0.738, 0.738), (EXT8, 0.780, 0.780), (THREE_BIT, 0.656, 0.656)],
}


def selector_bits(K: int) -> int:
    """ceil(log2 K): bits to index K classes (0 for K = 1)."""
    return 0 if K <= 1 else int(math.ceil(math.log2(K)))


def side_bits(candidates) -> int:
    """Stored side bits per block: only (transform, grid) reaches the decoder."""
    return selector_bits(len({(t, GRID_OF[s]) for t, s in _parse(candidates)}))


def bits_per_element(b: int, side: int, scale_bytes: int = 4) -> float:
    """Total storage: 4 code bits + scale + side bits, per element."""
    return 4.0 + 8.0 * scale_bytes / b + side / b


def sign_vectors(b: int, masks=None):
    """(d1, d2, d3) as +-1 float vectors of length b."""
    return tuple(np.array([-1.0 if (m >> i) & 1 else 1.0 for i in range(b)])
                 for m in (SIGN_MASKS[b] if masks is None else masks))


def _parse(candidates):
    return [(TRANSFORMS.index(c.split("/")[0]), SCALES.index(c.split("/")[1])) for c in candidates]


def _fwht(z):
    """Orthonormal Sylvester FWHT along axis 1 of (T, b); same op order as the H2 reference."""
    T, b = z.shape
    y, h = z, 1
    while h < b:                                   # static log2(b) butterfly stages
        y = y.reshape(T, b // (2 * h), 2, h)
        y = np.stack((y[:, :, 0, :] + y[:, :, 1, :], y[:, :, 0, :] - y[:, :, 1, :]), axis=2)
        h *= 2
    return y.reshape(T, b) * (2.0 ** (-0.5 * (b.bit_length() - 1)))


def _rn187(s):
    """IEEE RNE to (1,8,7) via binary32 (same bit trick as verify/float_formats.rn_1_8_7)."""
    bits = np.asarray(s, dtype=np.float32).view(np.uint32)
    r = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(np.float32).astype(np.float64)


def _scale(amax, si: int, scale_fmt: str):
    pos, r = amax > 0, RULE[si]
    am = np.where(pos, amax, 1.0)
    if r == 0:
        s = am / 6.0
    elif r == 1:
        s = am / 4.0
    else:                                          # E8M0, rounded up (power of two, exact)
        mant, e = np.frexp(am / 6.0)
        s = np.ldexp(1.0, np.where(mant == 0.5, e - 1, e))
        s = np.where(am > 6.0 * s, 2.0 * s, s)
    s = np.where(pos, s, 1.0)
    if scale_fmt == "187":
        s = _rn187(s)
    elif scale_fmt == "e4m3":                      # RNE to 4 significant bits (exponent range unbounded)
        mant, e = np.frexp(s)
        s = np.ldexp(np.rint(mant * 16.0) / 16.0, e)
    return np.where(s > 0, s, 1.0)


def _round_idx(a, g: int = 0):
    """Grid-g magnitude index of RN(a), a >= 0, ties to even index, saturating at 7 (= 6.0)."""
    m = MIDS[g]
    idx = np.searchsorted(m, a, side="left")
    tie = (idx < 7) & (a == m[np.minimum(idx, 6)])
    return idx + (tie & (idx % 2 == 1))


def _tile_candidates(xt, cand, d, invalid, scale_fmt):
    """Yield (j, err, code, s) for every candidate on one tile xt (T, b). err = block SSE on valid
    entries: transform domain (Parseval) when invalid is None, else x domain with the pad masked."""
    Y = {t: xt if t == 0 else _fwht(xt * d[t - 1]) for t in sorted({t for t, _ in cand})}
    AM = {t: np.max(np.abs(Y[t]), axis=1) for t in Y}
    for j, (t, si) in enumerate(cand):             # static loop over the K candidates
        s = _scale(AM[t], si, scale_fmt)
        v = Y[t] / s[:, None]
        k = _round_idx(np.abs(v), GRID_OF[si])
        yq = np.copysign(GRIDS[GRID_OF[si]][k], v) * s[:, None]
        if invalid is None:
            err = np.sum((Y[t] - yq) ** 2, axis=1)
        else:                                      # shape-static tail path (n % b != 0)
            xh = yq if t == 0 else _fwht(yq) * d[t - 1]
            err = np.sum(np.where(invalid, 0.0, (xt - xh) ** 2), axis=1)
        code = (k | (np.signbit(v).astype(np.int64) << 3)).astype(np.uint8)
        yield j, err, code, s


def _prep(x, b, signs):
    x = np.asarray(x, dtype=np.float64)
    lead, n = x.shape[:-1], x.shape[-1]
    nb = -(-n // b)
    X = np.zeros((int(np.prod(lead, dtype=np.int64)), nb * b))
    X[:, :n] = x.reshape(-1, n)
    d = sign_vectors(b) if signs is None else signs
    return X.reshape(-1, b), lead, n, nb, d


def _tile_mask(t0, T, nb, b, pad):
    if pad == 0:
        return None
    tail = (np.arange(t0, t0 + T) % nb) == nb - 1
    return tail[:, None] & (np.arange(b) >= b - pad)[None, :]


def encode(x, b: int = 16, candidates=ALL_CANDIDATES, scale_fmt: str = "fp64", signs=None,
           tile_blocks: int = TILE_BLOCKS):
    """x (..., n) -> codes (..., nb*b) uint8, scales (..., nb), selectors (..., nb) uint8."""
    blocks, lead, n, nb, d = _prep(x, b, signs)
    cand, NB, pad = _parse(candidates), blocks.shape[0], nb * b - n
    codes = np.empty((NB, b), dtype=np.uint8)
    scales = np.empty(NB)
    sel = np.empty(NB, dtype=np.uint8)
    for t0 in range(0, NB, tile_blocks):           # tile loop (BLOCK of blocks)
        xt = blocks[t0:t0 + tile_blocks]
        T = xt.shape[0]
        best = np.full(T, np.inf)
        bc, bs, bj = np.zeros((T, b), np.uint8), np.ones(T), np.zeros(T, np.uint8)
        for j, err, code, s in _tile_candidates(xt, cand, d, _tile_mask(t0, T, nb, b, pad), scale_fmt):
            upd = err < best                       # running argmin, branch-free
            best = np.where(upd, err, best)
            bc = np.where(upd[:, None], code, bc)
            bs = np.where(upd, s, bs)
            bj = np.where(upd, np.uint8(j), bj)
        codes[t0:t0 + T], scales[t0:t0 + T], sel[t0:t0 + T] = bc, bs, bj
    return codes.reshape(lead + (nb * b,)), scales.reshape(lead + (nb,)), sel.reshape(lead + (nb,))


def decode(codes, scales, selectors, candidates=ALL_CANDIDATES, n=None, signs=None,
           tile_blocks: int = TILE_BLOCKS):
    """Inverse of encode: xhat_block = T_sel^{-1}(s * GRID_sel(code)); returns (..., n). Uses only the
    (transform, grid) class of each selector, never its scale rule."""
    scales = np.asarray(scales, dtype=np.float64)
    lead, nb = scales.shape[:-1], scales.shape[-1]
    b = codes.shape[-1] // nb
    n = nb * b if n is None else n
    C, S, J = codes.reshape(-1, b), scales.reshape(-1), np.asarray(selectors).reshape(-1)
    DT = np.stack((np.ones(b),) + tuple(sign_vectors(b) if signs is None else signs))
    tsel = np.array([t for t, _ in _parse(candidates)])
    gsel = np.array([GRID_OF[si] for _, si in _parse(candidates)])
    out = np.empty((C.shape[0], b))
    for t0 in range(0, C.shape[0], tile_blocks):   # tile loop; per-block transform by select
        c, s, jj = C[t0:t0 + tile_blocks], S[t0:t0 + tile_blocks], J[t0:t0 + tile_blocks]
        t, k = tsel[jj], (c & 7).astype(np.int64)
        q = GRIDS[gsel[jj][:, None], k]            # per-block grid gather
        u = np.where((c >> 3).astype(bool), -q, q) * s[:, None]
        v = _fwht(u) * DT[t]                       # one shared inverse FWHT, per-block sign gather
        out[t0:t0 + tile_blocks] = np.where((t == 0)[:, None], u, v)
    return out.reshape(lead + (nb * b,))[..., :n]


def candidate_sse(x, b: int = 16, candidates=ALL_CANDIDATES, scale_fmt: str = "fp64", signs=None):
    """Per-candidate per-block SSE, shape (K, ..., nb): benchmark / subset-search helper."""
    blocks, lead, n, nb, d = _prep(x, b, signs)
    E = np.empty((len(candidates), blocks.shape[0]))
    for j, err, _, _ in _tile_candidates(blocks, _parse(candidates), d,
                                         _tile_mask(0, blocks.shape[0], nb, b, nb * b - n), scale_fmt):
        E[j] = err
    return E.reshape((len(candidates),) + lead + (nb,))


def choose_K(b: int, extra_bits_per_elem: float, target: float = 0.20, robust: bool = True):
    """Static guard: among PARETO subsets within the side-bit budget, the cheapest (side bits, then K) whose
    measured reduction vs four-over-six is >= target, else the best affordable one. Four-over-six (0 side
    bits) is always affordable; robust=True uses the worst ratio over the dense input families."""
    col = 2 if robust else 1
    ok = [p for p in PARETO[b] if side_bits(p[0]) / b <= extra_bits_per_elem + 1e-12]
    hit = [p for p in ok if 1.0 - p[col] >= target]
    if hit:
        return min(hit, key=lambda p: (side_bits(p[0]), len(p[0])))[0]
    return min(ok, key=lambda p: p[col])[0]


def costs(b: int, candidates, scale_bytes: int = 4) -> dict:
    """Op model per element (flops + compares) and storage per element (side bits, not log2 K)."""
    cand = _parse(candidates)
    rot = len({t for t, _ in cand if t > 0})
    lb = b.bit_length() - 1
    K = len(cand)                                  # quantize: mul, 3 cmp, LUT (+2 per block for s)
    enc = rot * (lb + 2) + len({t for t, _ in cand}) * (b - 1) / b + K * (5 + 2.0 / b)
    enc += (K > 1) * K * (5 + 1.0 / b)             # error q*s, sub, sq, acc + select; argmin per block
    dec = 2 + (lb + 3 if rot else 0)
    sb = side_bits(candidates)
    return {"enc_ops": enc, "dec_ops": dec, "bits": bits_per_element(b, sb, scale_bytes),
            "selector_bits_per_elem": sb / b, "bytes_per_elem": bits_per_element(b, sb, scale_bytes) / 8.0}
