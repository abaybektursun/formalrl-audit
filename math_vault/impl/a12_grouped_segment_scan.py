"""A12: grouped short-segment programs for the packed 1-semiseparable scan (block-diagonal chunks, THM-A12).

impl/a11 aligns chunks to segments: exact and bitwise per-row, but one program per short segment (3.6x the absolute
chunk count on RL-like packs; measured slower, Megatron #8852). A12 keeps the segment alignment and packs short segments:
  * every segment is padded to a multiple of SLOT = 32 rows with no-op tokens (same segment id, x = B = C = 0,
    Delta = 0 when dt_min = 0), so every piece starts on a 32-row boundary and every J tile of A8 (BN 32 / 16) is full;
  * segments longer than C are split into C-row chunks from their own start (as A11);
  * segments of padded length <= C are packed next-fit, in stream order, into programs of <= C rows (contiguous);
  * impl/a8 with explicit bounds restarts its prefix sums at every segment start inside a chunk, so each piece performs
    the operations of its own per-row run: per-token outputs/cotangents are bitwise those of a per-row run with this rule.
The (16 x 16) sub-tiles of L o (C B^T) outside the pieces' diagonal blocks are exact zeros (segment masks): a port skips
them with the host-built table of offsets and real lengths (`program_table`); `cost` counts them as skipped, so grouped
MACs equal impl/a11's: the gain over a11 is 2.2-8x fewer programs at absolute-like program counts. Guard (`plan`):
programs <= 4 ceil(T/C) and >= 1 saved carried boundary per 4 extra programs (sys-w4), else absolute.

    y, ctx = scan_forward(x, dt, A_log, B, Cm, cu, dt_bias, D, eng="bf16x1");  g = scan_backward(ybar, ctx)
"""
import numpy as np

from a8_tiled_semisep_scan import CHUNK, ssd_backward, ssd_forward
from a11_segment_aware_scan import MMA_ROWS
from i2_varlen_compaction import offsets

SLOT = 32                      # lcm(BN_FWD = 32, BN_BWD = 16, MMA k-step 16): piece offsets = 0 mod SLOT -> bitwise
PAD_DT = -1e4                  # softplus(PAD_DT + bias) = 0 -> Delta = max(0, dt_min): a no-op token when dt_min = 0


def layout(lengths, C=CHUNK, slot=SLOT):
    """Padded stream and programs: src[t] = source token of padded row t (-1: padding), seg ids, padded offsets, bounds
    (one (s, e) per program), and per program the list of (piece start, piece end) in padded rows."""
    L = np.asarray(lengths, np.int64)
    if C % slot:
        raise ValueError("C must be a multiple of the slot")
    Lp = -(-L // slot) * slot
    cu, cup = offsets(L), offsets(Lp)
    src = np.full(int(cup[-1]), -1, np.int64)
    for a, ap, n in zip(cu[:-1], cup[:-1], L):
        src[ap:ap + n] = np.arange(a, a + n)
    seg = np.repeat(np.arange(len(L)), Lp)
    bounds, pieces, grp = [], [], []
    for a, n in zip(cup[:-1].tolist(), Lp.tolist()):
        if n == 0:
            continue
        if n > C or (grp and grp[-1][1] - grp[0][0] + n > C):                  # close the open group
            if grp:
                bounds.append((grp[0][0], grp[-1][1])); pieces.append(grp); grp = []
        if n > C:
            for s in range(a, a + n, C):
                bounds.append((s, min(s + C, a + n))); pieces.append([(s, min(s + C, a + n))])
        else:
            grp.append((a, a + n))
    if grp:
        bounds.append((grp[0][0], grp[-1][1])); pieces.append(grp)
    return dict(src=src, seg=seg, cu_pad=cup, bounds=bounds, pieces=pieces, T=int(cu[-1]), Tp=int(cup[-1]))


def program_table(lay):
    """Per program: start row and its pieces as (offset from the program start, REAL rows): the host-built table a port
    reads to skip off-diagonal and pad-only (16 x 16) sub-tiles (at most C / SLOT pieces per program: static size)."""
    real = lambda a, e: int(np.sum(lay["src"][a:e] >= 0))
    return [(s, [(a - s, real(a, e)) for a, e in p]) for (s, _), p in zip(lay["bounds"], lay["pieces"])]


def _gather(v, src, fill=0.0):
    ok = (src >= 0).reshape((-1,) + (1,) * (np.ndim(v) - 1))
    return np.where(ok, np.asarray(v)[np.maximum(src, 0)], fill)


def scan_forward(x, dt, A_log, B, Cm, cu, dt_bias=None, D=None, dt_min=0.0, dt_max=np.inf, eng="fp64", C=CHUNK,
                 slot=SLOT):
    """Packed scan with resets at segment starts, run as grouped block-diagonal programs over the padded stream."""
    L = np.diff(np.asarray(cu))
    if int(np.sum(L)) == 0:
        raise ValueError("empty pack (cu_seqlens[-1] == 0): nothing to scan")
    lay = layout(L, C, slot)
    src = lay["src"]
    y, _, ctx = ssd_forward(_gather(x, src), _gather(dt, src, PAD_DT), A_log, _gather(B, src), _gather(Cm, src),
                            lay["seg"], dt_bias, D, None, dt_min, dt_max, eng=eng, chunk=C, bounds=lay["bounds"])
    ctx["layout"] = lay
    return y[src >= 0], ctx


def scan_backward(ybar, ctx):
    """Cotangents of x, dt, B, C (per token, real tokens only), dt_bias (sum over real tokens), A_log, D."""
    lay = ctx["layout"]
    real = lay["src"] >= 0
    yb = np.zeros((lay["Tp"],) + ybar.shape[1:])
    yb[real] = ybar
    g = ssd_backward(yb, ctx)
    out = {k: g[k][real] for k in ("x", "dt", "B", "C")}
    out.update(dt_bias=out["dt"].sum(0), A_log=g["A_log"], h0=g["h0"])
    if "D" in g:
        out["D"] = g["D"]
    return out


def _macs(chunks, H, P, G, N, g, s):
    """Forward + backward MMA-granular MACs of chunks given as (real rows, carry-in, carry-out). Tile terms (C x C work,
    real rows rounded up to g: pad-only sub-tiles are skipped) for every chunk; state terms (local state, carry-in,
    costate, K6 carry products: 3 s l N P per head and direction) only where a state is carried (THM-A11 / SYS-W3)."""
    tot = 0.0
    for n, cin, cout in chunks:
        le = -(-n // g) * g
        tot += 2 * G * le * le * N + H * (2 * s * le * le * P + le * le * P + 2 * s * le * le * N)
        tot += H * s * n * N * P * (3 * cin + 3 * cout)
    return tot


def _chunks(bounds, seg, src=None):
    real = (lambda a, b: b - a) if src is None else (lambda a, b: int(np.sum(src[a:b] >= 0)))
    return [(real(a, b), bool(a > 0 and seg[a] == seg[a - 1]), bool(b < len(seg) and seg[b] == seg[b - 1]))
            for a, b in bounds]


def cost(lengths, C=CHUNK, slot=SLOT, H=64, P=64, G=8, N=128, g=MMA_ROWS, eng="bf16x1"):
    """Per pack, all three schedules under one MAC model (`_macs`): absolute chunks, impl/a11 segment-aligned chunks and
    grouped programs (equal to a11's MACs: same diagonal blocks); programs, padded rows, carried state boundaries."""
    from a11_segment_aware_scan import absolute_bounds, segment_bounds
    L = np.asarray(lengths, np.int64)
    s, T = (2 if eng == "bf16x2" else 1), int(L.sum())
    lay = layout(L, C, slot)
    seg = np.repeat(np.arange(len(L)), L)
    ab, sg = absolute_bounds(T, C), segment_bounds(offsets(L), C)
    pcs = [pc for p in lay["pieces"] for pc in p]
    m_ab, m_sg = _macs(_chunks(ab, seg), H, P, G, N, g, s), _macs(_chunks(sg, seg), H, P, G, N, g, s)
    m_gr = _macs(_chunks(pcs, lay["seg"], lay["src"]), H, P, G, N, g, s)
    carried = lambda bnd, sq: int(sum(sq[a] == sq[a - 1] for a, _ in bnd[1:]))
    return dict(T=T, segments=int(np.sum(L > 0)), slot=slot, grouped_macs=m_gr, absolute_macs=m_ab, segment_macs=m_sg,
                grouped_programs=len(lay["bounds"]), absolute_programs=len(ab), segment_programs=len(sg),
                padded_rows=lay["Tp"] - T, carried_abs=carried(ab, seg), carried_grouped=carried(lay["bounds"], lay["seg"]),
                ratio_vs_absolute=m_gr / m_ab, programs_vs_segment=len(lay["bounds"]) / len(sg))


def plan(lengths, C=CHUNK, margin=0.05, invariant=False, **kw):
    """'grouped' (slot 32, bitwise per-row) iff more than one segment, programs P12 <= 4 ceil(T/C) (static grid bound),
    saved carried boundaries >= 0.25 (P12 - ceil(T/C)) (sys-w4 sweep: worst modelled ratio 1.000 over 1,960 batches and
    7 hardware models) and it changes something (saves a boundary or >= margin MACs); `invariant`: always grouped.
    Else 'absolute' (a dense, single-segment or chunk-aligned batch runs the absolute schedule bit for bit)."""
    L = np.asarray(lengths, np.int64)
    if int(L.sum()) == 0:
        return dict(schedule="empty", T=0)
    c = cost(L, C, SLOT, **kw)
    Q, P12 = c["absolute_programs"], c["grouped_programs"]
    saved = c["carried_abs"] - c["carried_grouped"]
    useful = saved > 0 or c["grouped_macs"] < (1 - margin) * c["absolute_macs"]
    ok = c["segments"] > 1 and P12 <= 4 * Q and saved >= 0.25 * (P12 - Q) and useful
    return dict(schedule="grouped" if (ok or invariant) else "absolute", saved_boundaries=saved, extra_programs=P12 - Q,
                **c)
