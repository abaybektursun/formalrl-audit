"""A11: segment-aware chunking of the 1-semiseparable scan on packed (variable-length) batches.

Absolute chunks of C (impl/a8 default) straddle segments: every cross-segment entry of L o (C B^T) is exactly 0 but is
computed, and chunk boundaries sit at different offsets from each segment start than in a per-row run. Segment-aligned
chunking (`segment_bounds`) starts a chunk at every segment start and splits each segment into chunks of <= C from its
own start, so (THM-A11)
  * the result is BIT FOR BIT that of a per-row run with the same chunk rule (same chunk shapes and operations),
  * segments are isolated also for non-finite data: the reset is a select and an opener stores/reads no carry-in,
  * intra-chunk work is sum_chunks len^2 instead of C^2 per chunk (nothing is computed across segments),
  * the inter-chunk state passing never crosses a segment (each segment starts from the zero state).
Very short segments make small programs that underfill the matrix unit; `cost` charges every chunk dimension rounded
up to the MMA row granularity g. Fewer MACs is NOT less time: the fused SSD kernel is latency/L2-bound per chunk, and
Megatron #8852/PR #8854 measured segment-aligned chunks at 1.5x time and 2x forward peak for 1024 docs x 64 tokens
(+2 % for long documents). `plan` therefore keeps absolute chunks unless segment-aligned chunks save MACs WITHOUT adding
chunks (states/programs), or bitwise batch invariance is requested (`invariant=True`); a dense or single-segment batch
always runs the absolute schedule. Grouping short segments per program + storing only needed states (follow-up A12)
is what turns the MAC saving into time.
"""
import numpy as np

from a8_tiled_semisep_scan import CHUNK, ssd_backward, ssd_forward
from i2_varlen_compaction import offsets, segment_ids

MMA_ROWS = 16
PLAN_MARGIN = 0.05            # switch only for >= 5 % fewer MMA-granular MACs and <= 5 % more chunks


def segment_bounds(cu, C=CHUNK):
    """Contiguous chunks [(s, e)]: a chunk starts at every (non-empty) segment start, segments split every C tokens."""
    cu = np.asarray(cu, np.int64)
    out = []
    for a, b in zip(cu[:-1].tolist(), cu[1:].tolist()):
        out += [(s, min(s + C, b)) for s in range(a, b, C)]
    return out


def absolute_bounds(T, C=CHUNK):
    return [(s, min(s + C, T)) for s in range(0, T, C)]


def scan_forward(x, dt, A_log, B, Cm, cu, dt_bias=None, D=None, dt_min=0.0, dt_max=np.inf, eng="fp64", C=CHUNK,
                 schedule=None):
    """Packed scan with a state reset at every segment start. schedule: 'segment' | 'absolute' | None (= plan())."""
    L = np.diff(np.asarray(cu))
    T = int(np.asarray(cu)[-1])
    if T == 0:
        raise ValueError("empty pack (cu_seqlens[-1] == 0): nothing to scan")
    schedule = schedule or plan(L, C)["schedule"]
    bounds = segment_bounds(cu, C) if schedule == "segment" else absolute_bounds(T, C)
    y, _, ctx = ssd_forward(x, dt, A_log, B, Cm, segment_ids(cu), dt_bias, D, None, dt_min, dt_max, eng=eng,
                            chunk=C, bounds=bounds)
    ctx["schedule"] = schedule
    return y, ctx


def scan_backward(ybar, ctx):
    return ssd_backward(ybar, ctx)


def _chunk_macs(lens, H, P, G, N, g, s=1):
    """Forward + backward MACs of chunks of the given lengths (THM-A8 §4 per-chunk formula with C -> len rounded up to
    the MMA row granularity g for the C x C tiles; per-token C N P terms use the exact length)."""
    l = np.asarray(lens, np.float64)
    le = np.ceil(l / g) * g
    fwd = G * le * le * N + H * (s * le * le * P + 2 * s * l * N * P)
    bwd = G * le * le * N + H * (le * le * P + s * le * le * P + 2 * s * le * le * N + 4 * s * l * N * P)
    return float(np.sum(fwd + bwd))


def cost(lengths, C=CHUNK, H=64, P=64, G=8, N=128, g=MMA_ROWS, eng="bf16x1"):
    """Per sequence pack: MACs and program counts of absolute vs segment-aligned chunking."""
    L = np.asarray(lengths, np.int64)
    cu = offsets(L)
    T = int(cu[-1])
    s = 2 if eng == "bf16x2" else 1
    ab = [e - b for b, e in absolute_bounds(T, C)]
    sg = [e - b for b, e in segment_bounds(cu, C)]
    m_ab, m_sg = _chunk_macs(ab, H, P, G, N, g, s), _chunk_macs(sg, H, P, G, N, g, s)
    needed = int(np.sum(np.maximum(-(-L // C) - 1, 0)))               # states read by a successor chunk (< T / C)
    return dict(T=T, segments=int(np.sum(L > 0)), mean_len=float(T / max(1, np.sum(L > 0))), absolute_macs=m_ab,
                segment_macs=m_sg, ratio=m_sg / m_ab if m_ab else 1.0, absolute_chunks=len(ab), segment_chunks=len(sg),
                chunk_ratio=len(sg) / max(1, len(ab)), needed_states=needed)


def plan(lengths, C=CHUNK, g=MMA_ROWS, margin=PLAN_MARGIN, invariant=False, **kw):
    """'segment' if bitwise batch invariance is requested, or if segment-aligned chunks cost >= `margin` fewer
    MMA-granular MACs AND add <= `margin` chunks (per-chunk state/program cost dominates the measured time); else
    'absolute' (a dense or single-segment batch always runs the absolute schedule: zero regression)."""
    if int(np.sum(lengths)) == 0:
        return dict(schedule="empty", T=0)
    c = cost(lengths, C, g=g, **kw)
    cheaper = c["segment_macs"] < (1 - margin) * c["absolute_macs"] and c["chunk_ratio"] <= 1 + margin
    return dict(schedule="segment" if invariant or cheaper else "absolute", **c)
