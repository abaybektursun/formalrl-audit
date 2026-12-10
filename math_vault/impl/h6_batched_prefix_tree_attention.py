"""H6 -- batched-prefix (Hydragen-style) tree attention with a BITWISE contract: forward + backward on H1 trees.

Schedule.  Key blocks are aligned to ABSOLUTE path positions [j*BK, (j+1)*BK) (THM-H1 Thm 2, condition A).  For a query
row t of node v and block j, the OWNER is the node of path(v) that holds position min((j+1)*BK - 1, t).  All rows with the
same (j, owner) see the same key rows idx[owner][j*BK : (j+1)*BK] (causal/window masks are per row), so a work item
(j, owner) stacks those rows of ALL branches against ONE load of the key tile.  A block inside node u is owned by u and
shared by subtree(u); the block straddling a fork u -> {c_b} (it holds end(u)-1 and end(u)) is owned by each c_b and so is
processed PER BRANCH.  Items run in increasing j and use the per-node tile microkernel (row-deterministic, masked keys
exact no-ops), so every row executes the per-node op sequence: forward == H1 attn_fwd(det=True) == flattened, bit for bit.
Backward: dK/dV of a key accumulate one query row at a time in the FIXED order (preorder rank of the query node, then
position).  The items of block j are processed in preorder of their first node and each item is a contiguous preorder
range, so this equals the per-node backward bwd_pernode() bit for bit; dq of a row sums its blocks in increasing j.
Hardware: an item with descendant rows = one TMA-multicast KV tile load into a cluster of <= CLUSTER_MAX CTAs (one per
branch query tile; (m, l, acc) stay in registers); numpy processes the cluster's stacked rows as one array.  Inputs are
(1,8,7) values held in binary32 (cast by the caller); all accumulators binary32 (or binary64 in fp64 mode).
"""
import math
import numpy as np
from h1_tree_attention import Tree, attn_fwd as pernode_fwd, _scores, _rowsum, _pv, _mask, _blocks  # noqa: F401

BLOCK_K = 64                                             # absolute key block: identical in every schedule (bitwise)
FWD_TILE = {64: (128, 64), 128: (64, 64), 192: (64, 64)}  # D -> (BLOCK_Q, BLOCK_K), query-stationary forward
BWD_TILE = {64: (64, 64), 128: (32, 64), 192: (16, 64)}   # D -> (BLOCK_Q, BLOCK_K), KV-stationary backward
CLUSTER_MAX = 16                                         # CTAs sharing one multicast KV tile (non-portable cluster)
SRAM_LIMIT = 192 * 1024
GUARD_MIN_SPEEDUP = 1.02                                 # modelled speedup needed to leave the per-node schedule
STACK_SYNC_FRAC = 0.05                                   # ASSUMED stacked overhead (cluster sync, imbalance): calibrate
F_PEAK, BW_HBM = 989e12, 3.35e12                         # roofline MODEL constants (H100-SXM-class bf16 dense, HBM3)


def sram_bytes(D, bwd=False):
    """Per-CTA working set.  fwd: Q bf16, K+V bf16 double-buffered, S fp32, acc fp32, m+l fp32.
    bwd: K,V bf16, dK,dV fp32, Q+dO bf16 double-buffered, S+dS fp32, lse+delta fp32."""
    bq, bk = (BWD_TILE if bwd else FWD_TILE)[D]
    if not bwd:
        return 2 * bq * D + 8 * bk * D + 4 * bq * bk + 4 * bq * D + 8 * bq
    return 4 * bk * D + 8 * bk * D + 8 * bq * D + 8 * bq * bk + 8 * bq


assert all(sram_bytes(D, b) <= SRAM_LIMIT for D in FWD_TILE for b in (False, True))


# ------------------------------------------------------------------------------------------- schedule
def preorder(T):
    kids = [[] for _ in range(T.n)]
    for v in range(T.n):
        if T.parent[v] >= 0:
            kids[T.parent[v]].append(v)
    order, st = [], [v for v in range(T.n) if T.parent[v] < 0][::-1]
    while st:
        v = st.pop()
        order.append(v)
        st.extend(kids[v][::-1])
    return order


def schedule(T, Bk=BLOCK_K, W=None):
    """Work items [(j, owner, segs)] in execution order (j, preorder rank of first node); segs = [(row0, n)] per query
    node, in preorder.  Rows of node v need block j iff j*Bk <= t <= (j+1)*Bk + W - 2."""
    order = preorder(T)
    rank = np.empty(T.n, np.int64)
    rank[order] = np.arange(T.n)
    items = {}
    for v in order:
        L, off = int(T.lens[v]), int(T.off[v])
        if L == 0:
            continue
        pn = [u for u in T.path[v] if T.lens[u] > 0]
        po = np.array([T.off[u] for u in pn])
        for j in range((0 if W is None else max(0, off - W + 1)) // Bk, (off + L - 1) // Bk + 1):
            lo, hi = max(off, j * Bk), off + L - 1 if W is None else min(off + L - 1, (j + 1) * Bk + W - 2)
            if lo > hi:
                continue
            e = (j + 1) * Bk - 1                                    # last position of block j
            o = v if e >= off else pn[int(np.searchsorted(po, e, "right")) - 1]
            items.setdefault((j, o), []).append((int(T.start[v]) + lo - off, hi - lo + 1, v))
    out = [(j, o, sg) for (j, o), sg in items.items()]
    out.sort(key=lambda it: (it[0], rank[it[2][0][2]]))
    return out


def _rows(segs):
    return np.concatenate([np.arange(r0, r0 + n) for r0, n, _ in segs])


# ------------------------------------------------------------------------------------------- tile microkernels
def _fwd_tile(Q, Kt, Vt, msk, m, l, acc, det):
    """Online-softmax update of one (query rows x key tile) pair -- the H1 attn_fwd block body, op for op."""
    act = msk.any(1)
    S = np.where(msk, _scores(Q, Kt, det), -np.inf)
    mn = np.where(act, np.maximum(m, S.real.max(1)), m)
    a = np.exp(np.where(act, m - mn, 0))
    P = np.where(msk, np.exp(S - mn[:, None]), 0)
    l = np.where(act, l * a + _rowsum(P, det), l)
    acc = np.where(act[:, None], acc * a[:, None] + _pv(P, msk, Vt, det), acc)
    return mn, l, acc


def _bwd_tile(Q, G, ls, Dr, Kt, Vt, msk, dKt, dVt, det):
    """Accumulates dK/dV of the tile in place (one query row at a time if det) and returns dq/sc of the rows."""
    P = np.exp(np.where(msk, _scores(Q, Kt, det), -np.inf) - ls[:, None])   # masked: exact 0
    dS = P * (_scores(G, Vt, det) - Dr[:, None])
    if det:
        for i in range(len(Q)):                                 # FIXED order: masked rows add +-0 (exact no-op)
            dVt += P[i][:, None] * G[i]
            dKt += dS[i][:, None] * Q[i]
    else:
        dVt += P.T @ G
        dKt += dS.T @ Q
    return _pv(dS, msk, Kt, det)


# ------------------------------------------------------------------------------------------- forward / backward
@np.errstate(invalid="ignore")                               # no-sink rows: -inf - -inf in discarded lanes
def fwd_stacked(T, q, k, v, s, W=None, Bk=BLOCK_K, Bq=64, det=True, items=None):
    """Batched-prefix forward.  Same signature/semantics as H1 attn_fwd; returns o [U, dv], lse [U]."""
    dt = np.result_type(q, k, v, s)
    rdt = np.zeros((), dt).real.dtype
    Qs = q * rdt.type(1.0 / math.sqrt(q.shape[1]))
    m = np.full(T.U, np.real(s), dtype=rdt)
    l = np.zeros(T.U, dt) if np.isneginf(np.real(s)) else np.full(T.U, np.exp(s - np.real(s)), dt)
    acc = np.zeros((T.U, v.shape[1]), dt)
    for j, o, segs in (schedule(T, Bk, W) if items is None else items):
        ids = T.idx[o][j * Bk:(j + 1) * Bk]
        Kt, Vt = k[ids], v[ids]                                 # ONE tile load for all stacked branch rows
        R = _rows(segs)
        for a in range(0, len(R), CLUSTER_MAX * Bq):            # one multicast cluster of query tiles
            r = R[a:a + CLUSTER_MAX * Bq]
            msk = _mask(T.pos[r], j * Bk, j * Bk + len(ids), W)
            m[r], l[r], acc[r] = _fwd_tile(Qs[r], Kt, Vt, msk, m[r], l[r], acc[r], det)
    return acc / l[:, None], m + np.log(l)


def _bwd_init(q, o, dO):
    sc = 1.0 / math.sqrt(q.shape[1])
    return sc, q * sc, (dO * o).sum(1)                         # Q scaled exactly as in H1 attn_bwd


def bwd_stacked(T, q, k, v, s, o, lse, dO, W=None, Bk=BLOCK_K, Bq=64, det=True, items=None):
    """KV-stationary backward: one SRAM dK/dV tile per item streams every branch's query tiles in the fixed order.
    dO = PATH-SUMMED cotangent (THM-H1 Thm 3).  Returns dq, dk, dv, ds."""
    sc, Qs, Dr = _bwd_init(q, o, dO)
    dq, dk, dv = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
    for j, own, segs in (schedule(T, Bk, W) if items is None else items):
        ids = T.idx[own][j * Bk:(j + 1) * Bk]
        Kt, Vt, dKt, dVt = k[ids], v[ids], dk[ids], dv[ids]     # SRAM tiles (dK/dV continue from HBM value)
        R = _rows(segs)
        for a in range(0, len(R), Bq):
            r = R[a:a + Bq]
            msk = _mask(T.pos[r], j * Bk, j * Bk + len(ids), W)
            dq[r] += sc * _bwd_tile(Qs[r], dO[r], lse[r], Dr[r], Kt, Vt, msk, dKt, dVt, det)
        dk[ids], dv[ids] = dKt, dVt
    return dq, dk, dv, -np.sum(np.exp(s - lse) * Dr)


def bwd_pernode(T, q, k, v, s, o, lse, dO, W=None, Bk=BLOCK_K, Bq=64, det=True):
    """Per-node reference backward (H1 loop order, nodes in preorder) with the same microkernel and fixed row order."""
    sc, Qs, Dr = _bwd_init(q, o, dO)
    dq, dk, dv = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
    for nd in preorder(T):
        for a in range(0, int(T.lens[nd]), Bq):
            r = T.start[nd] + np.arange(a, min(a + Bq, int(T.lens[nd])))
            tq = T.pos[r]
            lo = 0 if W is None else max(0, int(tq[0]) - W + 1)
            for j0, j1 in _blocks(T, nd, lo, int(tq[-1]) + 1, Bk, "aligned"):
                ids, msk = T.idx[nd][j0:j1], _mask(tq, j0, j1, W)
                dKt, dVt = dk[ids], dv[ids]
                dq[r] += sc * _bwd_tile(Qs[r], dO[r], lse[r], Dr[r], k[ids], v[ids], msk, dKt, dVt, det)
                dk[ids], dv[ids] = dKt, dVt
    return dq, dk, dv, -np.sum(np.exp(s - lse) * Dr)


# ------------------------------------------------------------------------------------------- cost model + guard
def _counts(T, Bk=BLOCK_K, W=None, items=None):
    """Tile-level (query,key) pairs F_* and key-row streams kv_* per phase, read off the schedule."""
    acc = dict(F_sh=0, F_rest=0, kv_sh_pn=0, kv_sh_st=0, kv_rest=0)
    for j, o, segs in (schedule(T, Bk, W) if items is None else items):
        nk, nr, sn = len(T.idx[o][j * Bk:(j + 1) * Bk]), sum(n for _, n, _ in segs), len(segs)
        own = int(segs[0][2] == o)                              # owner's own rows: one stream in both schedules
        nown, desc = (segs[0][1] if own else 0), sn - own
        if desc >= 2:                                           # >= 2 descendant query nodes share this key tile
            acc["F_sh"] += (nr - nown) * nk
            acc["kv_sh_pn"] += nk * desc
            acc["kv_sh_st"] += nk * -(-desc // CLUSTER_MAX)
            nr, sn = nown, own
        acc["F_rest"] += nr * nk
        acc["kv_rest"] += nk * sn
    return acc


def fork_counts(B, P, L, Bk=BLOCK_K):
    """Closed form of _counts for a fork (prefix P, B branches of L tokens, full causal); no tree needed."""
    J, Pr = P // Bk, P % Bk
    j = np.arange(J, (P + L - 1) // Bk + 1)
    br = int(np.sum((P + L - np.maximum(P, j * Bk)) * np.minimum(Bk, P + L - j * Bk)))   # own + straddle tiles
    sh = int(B >= 2 and J >= 1)
    return dict(F_sh=sh * B * L * J * Bk, kv_sh_pn=sh * B * J * Bk, kv_sh_st=sh * -(-B // CLUSTER_MAX) * J * Bk,
                F_rest=Bk * (J * P - Bk * J * (J - 1) // 2) + Pr * Pr + B * br + (1 - sh) * B * L * J * Bk,
                kv_rest=P + B * (Pr + L) + (1 - sh) * B * J * Bk)


def _roofline(acc, U, D, H, nkv, F=F_PEAK, BW=BW_HBM):
    """Roofline MODEL (not a measurement), per layer, fwd + bwd.  One stream = one KV-reuse group: per-node = every
    query node streams its key tiles once; stacked = owner's own rows + ceil(#descendant nodes / CLUSTER_MAX) streams.
    Bytes per key row per stream: fwd 4*D*nkv (K,V bf16), bwd 20*D*nkv (+ dK,dV fp32 read-modify-write).  Query side per
    row (both): fwd H*(4D+4), bwd H*(10D+8).  FLOPs per tile pair: fwd 4DH, bwd 10DH.  Time = sum over phases {shared,
    rest} of max(FLOPs/F, bytes/BW); the stacked shared phase also pays STACK_SYNC_FRAC."""
    out = dict(acc)
    for ph, fq, kvb, qb in (("fwd", 4 * D * H, 4 * D * nkv, H * (4 * D + 4)),
                            ("bwd", 10 * D * H, 20 * D * nkv, H * (10 * D + 8))):
        t_rest = max(acc["F_rest"] * fq / F, (acc["kv_rest"] * kvb + U * qb) / BW)
        for sch in ("pn", "st"):
            t_sh = max(acc["F_sh"] * fq / F, acc["kv_sh_" + sch] * kvb / BW) * (1 + STACK_SYNC_FRAC * (sch == "st"))
            out[f"t_{ph}_{sch}"], out[f"t_{ph}_shared_{sch}"] = t_rest + t_sh, t_sh
            out[f"bytes_{ph}_{sch}"] = (acc["kv_rest"] + acc["kv_sh_" + sch]) * kvb + U * qb
        out[f"flops_{ph}"] = (acc["F_sh"] + acc["F_rest"]) * fq
    out["speedup"] = (out["t_fwd_pn"] + out["t_bwd_pn"]) / (out["t_fwd_st"] + out["t_bwd_st"])
    return out


def model(T, D=128, H=32, nkv=32, Bk=BLOCK_K, W=None, items=None): return _roofline(_counts(T, Bk, W, items), T.U, D, H, nkv)  # noqa: E501,E704


def _decide(md):
    return "stacked" if md["kv_sh_pn"] > md["kv_sh_st"] and md["speedup"] >= GUARD_MIN_SPEEDUP else "pernode"


def plan_fork(B, P, L, D=128, H=32, nkv=32, Bk=BLOCK_K):
    """GUARD as a function of (B, P, suffix length L, D) [+ heads].  Screens (each forces 'pernode'): B < 2; P < Bk (no
    shared tile); H/nkv * L >= 2 * F/BW (per-node shared phase compute-bound in fwd AND bwd: nothing to save).  Then
    'stacked' iff the modelled speedup >= GUARD_MIN_SPEEDUP, which fails when the prefix's own ~P^2/2 attention dwarfs
    the B*L*P shared phase (prefix share P/(P+L) too high for the branch work) or the sync overhead eats the saving."""
    md = _roofline(fork_counts(B, P, L, Bk), P + B * L, D, H, nkv)
    md.update(prefix_share=P / (P + L), intensity_pernode=H / nkv * L, ridge=F_PEAK / BW_HBM)
    return _decide(md), md


def plan(T, D=128, H=32, nkv=32, Bk=BLOCK_K, W=None):
    """Guard for a general tree (same model, counts read off the schedule).  B = 1 or P < Bk => 'pernode'."""
    md = model(T, D, H, nkv, Bk, W)
    return _decide(md), md


def attention_fwd(T, q, k, v, s, W=None, Bk=BLOCK_K, Bq=64, det=True, D_model=None, **kw):
    """Drop-in entry: guard, then the stacked or the per-node (H1) forward.  Both are bitwise equal when det=True."""
    mode, _ = plan(T, D_model or q.shape[1], W=W, Bk=Bk, **kw)
    if mode == "stacked":
        return fwd_stacked(T, q, k, v, s, W, Bk, Bq, det)
    return pernode_fwd(T, q, k, v, s, W, Bk, Bq, det=det)
