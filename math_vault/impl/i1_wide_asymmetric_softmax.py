"""I1: tiled online-softmax attention for wide (D = 512, 4 x 128 slices) and asymmetric (D_QK = 192, D_V = 128) heads,
native GQA group broadcast (the G query heads of a KV head are stacked into one tile's rows: each K/V tile is loaded
once for all G heads, no replication), causal + optional band W + optional per-head sink logit, optional segment ids
(packed variable-length batches, used by impl/i2_varlen_compaction.py).

    S_tj = q_t.k_j / sqrt(D_QK),  admissible j: j <= t, j > t - W, seg_j == seg_t,
    p_tj = e^{S_tj} / (e^{s_h} + sum_j e^{S_tj}),  o_t = sum_j p_tj v_j,  lse_t = log(e^{s_h} + sum_j e^{S_tj}).
Shapes: q (Hq, N, Dqk), k (Hkv, N, Dqk), v (Hkv, N, Dv), Hq = G * Hkv (head h uses KV head h // G); sink (Hq,) or None.
Engines: 'fp64' exact; 'bf16' = (1,8,7) operand casts on every GEMM operand (Q, K, V, P, dO, dS), binary32 accumulation,
binary32 softmax state and exp. Loop nest = GPU programs: forward grid (KV head, query tile); backward grid (KV head, key
tile) with dQ accumulated per query tile in a fixed order (a separate dQ program or deterministic atomics on hardware).
Key tiles are aligned to absolute positions and only tiles meeting the causal / band / segment structure are visited.
"""
import math

import numpy as np

SRAM_LIMIT = 192 * 1024
GMAX = 16                    # at most 16 query heads stacked per program; larger groups (MQA) loop over sub-groups
STATS = dict(fwd_visits=0, bwd_visits=0)        # (query tile, key tile) visits per KV head and sub-group, for cost()
f32 = np.float32


def _require(cond, msg):
    if not cond:                                     # explicit check (asserts vanish under python -O)
        raise ValueError(msg)


def rn(x):
    b = np.asarray(x, f32).view(np.uint32)
    return ((b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(f32)


def tiles(Dqk, Dv, G):
    """Positions per program (BM fwd, BMB bwd), key tiles (BN fwd, BNB bwd), D slice: the stacked row counts G*BM are
    fixed (32 / 16 rows for D = 512, 64 / 32 rows for D <= 256), so every program fits SRAM_LIMIT for any G."""
    Gp = min(G, GMAX)
    if max(Dqk, Dv) > 256:
        return dict(BM=max(1, 32 // Gp), BN=64, BNB=16, BMB=max(1, 16 // Gp), DS=128, Gp=Gp)
    return dict(BM=max(1, 64 // Gp), BN=64, BNB=64, BMB=max(1, 32 // Gp), DS=128, Gp=Gp)


def sram_plan(Dqk, Dv, G):
    """Per-program bytes (bf16 operands 2 B, binary32 state/accumulators 4 B); asserted <= SRAM_LIMIT."""
    t = tiles(Dqk, Dv, G)
    R, Rb, BN, BNB, DS = t["Gp"] * t["BM"], t["Gp"] * t["BMB"], t["BN"], t["BNB"], t["DS"]
    fwd = dict(Q=2 * R * Dqk, O_acc=4 * R * Dv, K_slice=2 * BN * min(DS, Dqk), V_slice=2 * BN * min(DS, Dv),
               S=4 * R * BN, P=2 * R * BN, m_l_lse=3 * 4 * R)
    bwd = dict(K=2 * BNB * Dqk, V=2 * BNB * Dv, dK_acc=4 * BNB * Dqk, dV_acc=4 * BNB * Dv, Q=2 * Rb * Dqk,
               dO=2 * Rb * Dv, S_P=4 * Rb * BNB, dP_dS=4 * Rb * BNB, P_dS_bf16=2 * 2 * Rb * BNB,
               dQ_part=4 * Rb * Dqk, lse_D=2 * 4 * Rb)
    out = dict(tiles=t, fwd=sum(fwd.values()), bwd=sum(bwd.values()), fwd_items=fwd, bwd_items=bwd)
    _require(out["fwd"] <= SRAM_LIMIT and out["bwd"] <= SRAM_LIMIT, f"SRAM plan exceeds {SRAM_LIMIT}: {out}")
    return out


def _mm(A, B, eng, DS=None):
    """A @ B; under 'bf16' operands are rounded to (1,8,7) and the contraction is accumulated slice by slice
    (D slices of DS columns, binary32 partial sums added in slice order)."""
    if eng == "fp64":
        return A @ B
    Kd = A.shape[-1]
    DS = DS or Kd
    acc = None
    for c0 in range(0, Kd, DS):
        part = np.matmul(rn(A[..., c0:c0 + DS]), rn(B[..., c0:c0 + DS, :]), dtype=f32)
        acc = part if acc is None else (acc + part).astype(f32)
    return acc


def _mask(tq, tk, sq, sk, W):
    m = (tk[None, :] <= tq[:, None]) & (sq[:, None] == sk[None, :])
    return m & (tk[None, :] > tq[:, None] - W) if W is not None else m


def _segments(seg):
    """[(a, b)]: the contiguous segments of a non-decreasing id array."""
    starts = np.concatenate([[0], np.flatnonzero(seg[1:] != seg[:-1]) + 1]) if len(seg) else np.zeros(0, np.int64)
    ends = np.concatenate([starts[1:], [len(seg)]]) if len(seg) else starts
    return list(zip(starts.tolist(), ends.tolist()))


def _fwd_schedule(seg, W, BM, BN):
    """Per-segment tiling (FlashAttention-varlen style): query tiles and key tiles start at each segment's start and
    are clipped at its end, so every row runs exactly the tile shapes and sequence it would run if its segment were
    evaluated alone (packed == per-row bit for bit). Yields (p0, p1, [(j0, j1), ...])."""
    for a, b in _segments(seg):
        for p0 in range(a, b, BM):
            p1 = min(p0 + BM, b)
            lo = a if W is None else max(a, p0 - W + 1)
            yield p0, p1, [(j0, min(j0 + BN, b)) for j0 in range(a + (lo - a) // BN * BN, p1, BN)]


def _bwd_schedule(seg, W, BM, BN):
    """Per-segment key tiles, each with the per-segment query tiles that can see it. Yields (j0, j1, [(p0, p1), ...])."""
    for a, b in _segments(seg):
        for j0 in range(a, b, BN):
            j1 = min(j0 + BN, b)
            hi = b if W is None else min(b, j1 - 1 + W)
            yield j0, j1, [(p0, min(p0 + BM, b)) for p0 in range(a + (j0 - a) // BM * BM, hi, BM)]


def _setup(q, k, sink, seg, eng):
    Hq, N, Dqk = q.shape
    _require(eng in ("fp64", "bf16"), f"unknown engine {eng!r}")
    _require(Hq % k.shape[0] == 0, "Hq must be a multiple of Hkv (G = Hq // Hkv query heads per KV head)")
    G = Hq // k.shape[0]
    dt = np.float64 if eng == "fp64" else f32
    seg = np.zeros(N, np.int64) if seg is None else np.asarray(seg, np.int64)
    _require(np.all(np.diff(seg) >= 0), "segment ids must be non-decreasing (contiguous runs); reused ids would leak")
    start = np.concatenate([[0], np.flatnonzero(seg[1:] != seg[:-1]) + 1])
    seg_start = np.repeat(start, np.diff(np.concatenate([start, [N]])))
    s = np.full(Hq, -np.inf) if sink is None else np.asarray(sink, np.float64)
    return Hq, N, Dqk, G, dt, seg, seg_start, s


@np.errstate(invalid="ignore")          # -inf - -inf only in lanes that np.where discards
def attn_fwd(q, k, v, sink=None, W=None, seg=None, eng="fp64", bm=None):
    """Returns o (Hq, N, Dv) and lse (Hq, N). Every row has an admissible key (its own position) since W >= 1.
    bm overrides the positions per query tile (impl/i4 D_V-split programs: 2 x BM rows over half of D_V)."""
    _require(W is None or W >= 1, "band W must be >= 1")
    Hq, N, Dqk, G, dt, seg, seg_start, s = _setup(q, k, sink, seg, eng)
    Hkv, Dv = k.shape[0], v.shape[2]
    t = tiles(Dqk, Dv, G)
    BM, BN, DS = bm or t["BM"], t["BN"], t["DS"]
    sc = 1.0 / math.sqrt(Dqk)
    o, lse = np.zeros((Hq, N, Dv), dt), np.zeros((Hq, N), dt)
    Gp = t["Gp"]
    for h, g0 in [(h, g0) for h in range(Hkv) for g0 in range(0, G, Gp)]:   # grid axis 0: (KV head, head sub-group)
        heads = np.arange(h * G + g0, h * G + min(g0 + Gp, G))
        for p0, p1, ktiles in _fwd_schedule(seg, W, BM, BN):          # grid axis 1: per-segment query tile
            tq = np.tile(np.arange(p0, p1), len(heads))                # rows = (head, position), head-major
            Q = q[heads, p0:p1].reshape(-1, Dqk).astype(dt)
            sh = np.repeat(s[heads], p1 - p0)
            m = sh.astype(dt)
            l = np.where(np.isneginf(sh), 0, 1).astype(dt)
            acc = np.zeros((len(tq), Dv), dt)
            for j0, j1 in ktiles:                                      # key tiles: causal / band / segment skipped
                tk = np.arange(j0, j1)
                STATS["fwd_visits"] += 1
                msk = _mask(tq, tk, seg[tq], seg[tk], W)
                act = msk.any(1)
                if not act.any():
                    continue
                S = np.where(msk, _mm(Q, k[h, j0:j1].T.astype(dt), eng, DS) * dt(sc), -np.inf)   # scale after the GEMM
                mn = np.where(act, np.maximum(m, S.max(1)), m)
                a = np.exp(np.where(act, m - mn, 0)).astype(dt)
                P = np.where(msk, np.exp(S - mn[:, None]), 0).astype(dt)
                l = np.where(act, l * a + P.sum(1), l).astype(dt)
                acc = np.where(act[:, None], acc * a[:, None] + _mm(P, v[h, j0:j1].astype(dt), eng, DS), acc).astype(dt)
                m = mn
            safe = np.where(l > 0, l, 1)
            o[heads, p0:p1] = (acc / safe[:, None]).reshape(len(heads), p1 - p0, Dv)
            lse[heads, p0:p1] = np.where(l > 0, m + np.log(safe), -np.inf).reshape(len(heads), p1 - p0)
    return o, lse


def attn_bwd(q, k, v, o, lse, do, sink=None, W=None, seg=None, eng="fp64", dlse=None):
    """Exact reverse mode of attn_fwd for cotangents (do, dlse); dlse (Hq, N) optional (lse is used by context-parallel
    merges and z-losses). Returns dq, dk, dv (dk, dv summed over the G heads of each group), dsink."""
    Hq, N, Dqk, G, dt, seg, seg_start, s = _setup(q, k, sink, seg, eng)
    Hkv, Dv = k.shape[0], v.shape[2]
    t = tiles(Dqk, Dv, G)
    BM, BN, DS = t["BMB"], t["BNB"], t["DS"]
    sc = 1.0 / math.sqrt(Dqk)
    D0 = np.sum(do.astype(dt) * o.astype(dt), -1).astype(dt)          # D_t = dO_t . o_t
    Dt = D0 if dlse is None else (D0 - np.asarray(dlse, dt)).astype(dt)   # dS = P o (dP - D + dlse)
    rs = np.zeros((Hq, N), dt)                                         # row sums of the dS fed to the dQ product
    dq, dk, dv = np.zeros(q.shape, dt), np.zeros(k.shape, dt), np.zeros(v.shape, dt)
    psink = np.where(np.isneginf(s)[:, None], 0, np.exp(np.where(np.isneginf(s)[:, None], 0, s[:, None]) - lse))
    dsink = -np.sum(psink * Dt, 1)
    for h in range(Hkv):                                               # grid axis 0: KV head
        for j0, j1, qtiles in _bwd_schedule(seg, W, BM, BN):          # grid axis 1: per-segment key tile
            tk = np.arange(j0, j1)
            Kt, Vt = k[h, j0:j1].astype(dt), v[h, j0:j1].astype(dt)
            dK, dV = np.zeros((j1 - j0, Dqk), dt), np.zeros((j1 - j0, Dv), dt)
            for g0, (p0, p1) in [(g0, pq) for g0 in range(0, G, t["Gp"]) for pq in qtiles]:
                heads = np.arange(h * G + g0, h * G + min(g0 + t["Gp"], G))     # query tiles that see this key tile
                tq = np.tile(np.arange(p0, p1), len(heads))
                STATS["bwd_visits"] += 1
                msk = _mask(tq, tk, seg[tq], seg[tk], W)
                if not msk.any():
                    continue
                Q = q[heads, p0:p1].reshape(-1, Dqk).astype(dt)
                dO = do[heads, p0:p1].reshape(-1, Dv).astype(dt)
                L = lse[heads, p0:p1].reshape(-1)
                S = _mm(Q, Kt.T, eng, DS) * dt(sc)
                P = np.where(msk, np.exp(np.where(msk, S - L[:, None], -np.inf)), 0).astype(dt)
                dV = (dV + _mm(P.T, dO, eng, DS)).astype(dt)
                dP = _mm(dO, Vt.T, eng, DS)
                dS = np.where(msk, P * (dP - Dt[heads, p0:p1].reshape(-1)[:, None]), 0).astype(dt)  # select: no 0*NaN
                dK = (dK + _mm(dS.T, Q, eng, DS) * sc).astype(dt)
                dq[heads, p0:p1] += (_mm(dS, Kt, eng, DS) * sc).astype(dt).reshape(len(heads), p1 - p0, Dqk)
                rs[heads, p0:p1] += (rn(dS) if eng != "fp64" else dS).sum(1).reshape(len(heads), p1 - p0)
            dk[h, j0:j1], dv[h, j0:j1] = dK, dV
    # rank-1 dQ epilogue (precision + symbolic subagents): dQ_t = sum_j dS_tj (k_j - m) + (sum_j dS_tj) m holds for any m;
    # replace the rounded row sum by its exact value p_sink D_t + (1 - p_sink) dlse_t with m = the segment's key mean,
    # removing the error that keys sharing a mean put on every row (exact in exact arithmetic; per-segment mean keeps
    # packed == per-row bitwise)
    kq = rn(k) if eng != "fp64" else k
    kbar = np.zeros(k.shape, dt)
    for a, b in _segments(seg):
        kbar[:, a:b] = kq[:, a:b].mean(1, keepdims=True)
    exact = (D0 - (1 - psink) * Dt).astype(dt)
    dq -= (sc * (rs - exact))[..., None] * kbar[np.arange(Hq) // G]
    return dq, dk, dv, dsink


def cost(N, Dqk, Dv, Hq=32, G=4, W=None, train=True, bytes_op=2):
    """Per layer, counted from this module's program grid (no segments). FLOPs: 2 per MAC over the COMPUTED tile
    entries (masked entries inside visited tiles included) and over admissible pairs. HBM bytes: forward reads Q once,
    K/V once per (query tile, key tile) visit, writes O and lse; backward reads K/V once per key-tile program and
    Q, dO, lse, D once per (key tile, query tile) visit, read-modify-writes the binary32 dQ partial per visit, writes
    dK, dV. Baselines: 'padded' (D_V padded to D_QK) and 'replicated' (K/V materialised for all Hq heads)."""
    t = tiles(Dqk, Dv, G)
    R = t["Gp"] * t["BM"]

    z = np.zeros(N, np.int64)
    vf = sum(len(kt) for _, _, kt in _fwd_schedule(z, W, t["BM"], t["BN"]))
    vb = sum(len(qt) for _, _, qt in _bwd_schedule(z, W, t["BMB"], t["BNB"]))
    pairs = N * (N + 1) // 2 if W is None or W >= N else W * (W + 1) // 2 + (N - W) * W
    Hkv, subg = Hq // G, -(-G // t["Gp"])

    def one(dv_):
        ent_f = Hq * vf * t["BM"] * t["BN"]
        ent_b = Hq * vb * t["BMB"] * t["BNB"]
        fl = 2 * ent_f * (Dqk + dv_) + (2 * ent_b * (3 * Dqk + 2 * dv_) if train else 0)
        fwd_b = Hq * N * Dqk * bytes_op + Hkv * subg * vf * t["BN"] * (Dqk + dv_) * bytes_op + Hq * N * (dv_ * bytes_op + 4)
        bwd_b = (Hkv * N * (Dqk + dv_) * bytes_op * 2 + Hq * vb * t["BMB"] * ((Dqk + dv_) * bytes_op + 8)
                 + Hq * vb * t["BMB"] * Dqk * 4 * 2) if train else 0
        return dict(flops=fl, flops_admissible=Hq * pairs * 2 * ((Dqk + dv_) + ((3 * Dqk + 2 * dv_) if train else 0)),
                    bytes=fwd_b + bwd_b, bytes_fwd=fwd_b, bytes_bwd=bwd_b, kv_storage=Hkv * N * (Dqk + dv_) * bytes_op)

    native, padded = one(Dv), one(max(Dqk, Dv))
    rep = dict(native)
    rep["kv_storage"] = Hq * N * (Dqk + Dv) * bytes_op
    rep["bytes"] = native["bytes"] + rep["kv_storage"] + native["kv_storage"]      # repeat pass: read + write
    return dict(N=N, Dqk=Dqk, Dv=Dv, W=W, native=native, padded=padded, replicated=rep, rows_per_program=R,
                pv_flop_saving=1 - Dv / max(Dqk, Dv))
