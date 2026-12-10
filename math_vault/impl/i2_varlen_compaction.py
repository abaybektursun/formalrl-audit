"""I2: zero-padding variable-length (CSR) compaction and segmented-operator equivalence.

A padded batch X (B, Tmax, ...) with lengths L_b is packed into X_packed (T_tot, ...), T_tot = sum L_b, with
segment_offsets cu = [0, L_0, L_0 + L_1, ...] and per-token segment ids. On the packed sequence every operator resets at
segment starts, which makes it exactly the per-row computation on the unpadded rows (THM-I2):
  * causal (band / sink / GQA) attention  -> impl/i1_wide_asymmetric_softmax.attn_fwd/bwd with seg (block-diagonal mask;
    key tiles that do not meet a query tile's segment range are never visited),
  * K = 4 causal short conv               -> impl/a3_short_conv.conv_fwd/bwd with seg and a sentinel initial window,
  * chunked 1-semiseparable scan          -> impl/a8_tiled_semisep_scan.ssd_forward/backward with seg (state reset at
    every segment start; chunks of 128 may straddle segments).
Guard: pack iff pad_ratio = 1 - T_tot / (B Tmax) >= PAD_THRESHOLD; a dense batch (pad_ratio = 0) runs unchanged.
Padding positions carry no cotangent: unpack() scatters packed gradients into zeros.
"""
import numpy as np

from a3_short_conv import conv_bwd, conv_fwd
from a8_tiled_semisep_scan import ssd_backward, ssd_forward
from i1_wide_asymmetric_softmax import _require, attn_bwd, attn_fwd, tiles

PAD_THRESHOLD = 0.05
MIN_PAD_TOKENS = 128          # at least one 128-row GEMM tile of padding must be saved (systems-subagent calibration)


def offsets(lengths):
    """cu_seqlens: int64 array of length B + 1."""
    L = np.asarray(lengths, np.int64)
    _require(np.all(L >= 0), "lengths must be >= 0")
    return np.concatenate([[0], np.cumsum(L)])


def segment_ids(cu):
    """Segment id of every packed token (empty rows produce no tokens and no id gaps matter)."""
    return np.repeat(np.arange(len(cu) - 1), np.diff(cu))


def pad_ratio(lengths, Tmax):
    L = np.asarray(lengths)
    return 1.0 - L.sum() / (len(L) * Tmax) if len(L) and Tmax else 0.0


def plan(lengths, Tmax, threshold=PAD_THRESHOLD, min_pad_tokens=MIN_PAD_TOKENS):
    """'empty' if there is no token; 'packed' iff the padding saved is at least max(threshold * B * Tmax,
    min_pad_tokens) tokens (a plain 5 % rule regresses up to 1.1 % at N = 1024/2048 with 128-row GEMM tiles: 720 of
    290 304 Monte Carlo batches; this rule: 0); else 'padded'. A dense batch never packs."""
    T, BT = int(np.sum(lengths)), len(lengths) * Tmax
    if T == 0:
        return "empty"
    return "packed" if BT - T >= max(threshold * BT, min_pad_tokens) else "padded"


def _check(cu, T):
    cu = np.asarray(cu)
    _require(cu[0] == 0 and np.all(np.diff(cu) >= 0) and cu[-1] == T, "invalid segment_offsets for this packed length")
    _require(T > 0, "empty packed batch: plan() returns 'empty'; skip the layer")


def pack(xpad, lengths):
    """(B, Tmax, ...) -> (T_tot, ...), cu. Gather of the valid rows, in batch order."""
    cu = offsets(lengths)
    _require(np.all(np.asarray(lengths) <= xpad.shape[1]), "a length exceeds Tmax")
    out = np.empty((int(cu[-1]),) + xpad.shape[2:], xpad.dtype)
    for b in range(len(cu) - 1):                         # per-segment slice copies (faster than a fancy-index gather)
        out[cu[b]:cu[b + 1]] = xpad[b, :cu[b + 1] - cu[b]]
    return out, cu


def unpack(xp, cu, Tmax, fill=0.0):
    """(T_tot, ...) -> (B, Tmax, ...): scatter; padding positions get `fill` (0 for cotangents)."""
    B = len(cu) - 1
    out = np.full((B, Tmax) + xp.shape[1:], fill, dtype=xp.dtype)
    for b in range(B):
        out[b, :cu[b + 1] - cu[b]] = xp[cu[b]:cu[b + 1]]
    return out


# ------------------------------------------------------------------------------------------------ packed operators
def attention_fwd(q, k, v, cu, sink=None, W=None, eng="fp64"):
    """q (Hq, T_tot, Dqk), k, v (Hkv, T_tot, .) packed along the token axis."""
    _check(cu, q.shape[1])
    return attn_fwd(q, k, v, sink, W, segment_ids(cu), eng)


def attention_bwd(q, k, v, o, lse, do, cu, sink=None, W=None, eng="fp64"):
    _check(cu, q.shape[1])
    return attn_bwd(q, k, v, o, lse, do, sink, W, segment_ids(cu), eng)


def _window(K, C, dtype):
    return np.zeros((K - 1, C), dtype), np.full(K - 1, -1)   # sentinel segment: the first window is masked out


def conv_forward(w, cb, x, cu):
    _check(cu, x.shape[0])
    X0, s0 = _window(w.shape[0], x.shape[1], x.dtype)
    return conv_fwd(w, cb, x, X0, segment_ids(cu), s0)


def conv_backward(w, cb, x, cu, ybar):
    """Fused (recomputes v). Returns xbar, wbar, cbbar."""
    _check(cu, x.shape[0])
    X0, s0 = _window(w.shape[0], x.shape[1], x.dtype)
    xb, _, wb, cbb = conv_bwd(w, x, X0, segment_ids(cu), s0, None, ybar, cb=cb)
    return xb, wb, cbb


def scan_forward(x, dt, A_log, B, C, cu, dt_bias=None, D=None, dt_min=0.0, dt_max=np.inf, eng="fp64"):
    """Packed 1-semiseparable scan; returns y and the ctx for scan_backward (final state of the last segment only)."""
    _check(cu, x.shape[0])
    y, _, ctx = ssd_forward(x, dt, A_log, B, C, segment_ids(cu), dt_bias, D, None, dt_min, dt_max, eng=eng)
    return y, ctx


def scan_backward(ybar, ctx):
    return ssd_backward(ybar, ctx)


# ------------------------------------------------------------------------------------------------ cost model
def attention_tiles(cu, BM, BN, W=None):
    """(visited tile pairs, computed score entries, admissible pairs) of the I1 per-segment schedule on a packed batch:
    query and key tiles start at each segment's start and are clipped at its end."""
    L = np.diff(np.asarray(cu, np.int64))
    L = L[L > 0]
    if len(L) == 0:
        return 0, 0, 0
    tiles_, entries = 0, 0
    for l in np.unique(L):                               # segments of equal length have identical schedules
        cnt = int(np.sum(L == l))
        p0 = np.arange(0, l, BM)
        p1 = np.minimum(p0 + BM, l)
        lo = np.zeros_like(p0) if W is None else np.maximum(0, p0 - W + 1)
        j0 = lo // BN * BN
        n_k = -(-(p1 - j0) // BN)
        width = np.minimum(j0 + n_k * BN, l) - j0
        tiles_ += cnt * int(n_k.sum())
        entries += cnt * int(np.sum((p1 - p0) * width))
    adm = int(np.sum(L * (L + 1) // 2)) if W is None else \
        int(np.sum(np.where(L <= W, L * (L + 1) // 2, W * (W + 1) // 2 + (L - W) * W)))
    return tiles_, entries, adm


def cost(lengths, Tmax, H=4096, Dh=128, n_heads=32, K=4, C=128, N_state=128, bytes_act=2, BM=128, BN=128):
    """Per layer, forward MACs of a hybrid stack slice (attention scores + PV, K-tap conv over H channels, chunk scan,
    4 H^2 linear MACs per token) for the padded batch (every row computed to Tmax, masked attention tiles over the full
    causal triangle) vs the packed batch (incl. straddling-tile waste), plus gather/scatter and all-to-all bytes."""
    L = np.asarray(lengths, np.int64)
    B, T = len(L), int(L.sum())
    cu = offsets(L)
    _, ent_packed, _ = attention_tiles(cu, BM, BN)
    pad_cu = offsets(np.full(B, Tmax))
    _, ent_pad, _ = attention_tiles(pad_cu, BM, BN)
    attn = lambda ent: 2 * n_heads * Dh * ent
    tok = lambda n: n * (4 * H * H + K * H)
    scan = lambda n_chunks: n_chunks * (n_heads * (2 * C * C * Dh + 3 * C * N_state * Dh) + C * C * N_state)
    padded = attn(ent_pad) + tok(B * Tmax) + scan(B * (-(-Tmax // C)))
    packed = attn(ent_packed) + tok(T) + scan(-(-T // C))
    copies = (3 * T + B * Tmax) * H * bytes_act                   # gather (read + write T) + scatter (read T, write B*Tmax incl. zero fill)
    return dict(B=B, Tmax=Tmax, T_tot=T, pad_ratio=pad_ratio(L, Tmax), padded_macs=padded, packed_macs=packed,
                saving=1 - packed / padded, attn_entries=(ent_pad, ent_packed), copy_bytes=copies,
                a2a_bytes=(B * Tmax * H * bytes_act, T * H * bytes_act), plan=plan(L, Tmax))
