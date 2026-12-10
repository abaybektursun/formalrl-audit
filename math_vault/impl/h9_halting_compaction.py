"""H9 drop-in: host-sync-free row compaction for adaptive-depth halting (numpy 1-to-1 model of the tile kernels).

The host enqueues 3 launches per depth l = 1..P once (no reads).  Every launch keeps a STATIC grid of
T = ceil(N / BLOCK_M) row tiles.  Tile t exits at once iff t*BLOCK_M >= cnt[l]: cnt is a device array, zeroed once,
and the host never reads it.
  K1/K2  residual block on the ping buffer X[cur].  Masked BLOCK_M-row load, padding rows = PAD.  Explicit
         (BLOCK_M, BLOCK_N, BLOCK_K) loops, (1,8,7) operands, binary32 accumulators.  The epilogue scatters y to
         out[row_id] (the final scatter: out is always in original row order) and writes partial gate logits.
  K3     finalises the gate (fixed reduction order) and the flags c_i = valid_i & ~halt_i, then a local exclusive scan.
         scan="lookback": single pass, decoupled look-back (Merrill & Garland 2016) on per-depth status words
           (0 not ready, 1 aggregate, 2 inclusive prefix).
         scan="two_level": tile sums -> one-block scan of the T sums -> gather.  Same bytes + flags, +2 launches.
         Survivors are copied BITWISE out[id] -> X[nxt][dst] (stable: dst is increasing in t and i), ids -> ID[nxt].
         The last active tile writes cnt[l+1]; if no tile is active it stays 0 (zero-initialised).
compact=False: rows stay in place, a tile runs iff any of its rows is active (device-side any()), masked stores.
State storage: (1,8,7) by default.  It is the inter-depth format the uncompacted baseline already uses, and the
gather is a bit copy, so the format never affects equality; it halves gather bytes vs fp32 (STATE_BYTES).
Row determinism (notes/coord-4/h9_proofs.md Thm 1): each row's result depends only on its own data: fixed k
order, no cross-row statistic, RNG keyed by row id.  Then compact == uncompacted bitwise, all rows, all depths.
"""
import os
import sys

import numpy as np

_D = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_D, os.path.join(_D, "..", "verify")]
from float_formats import rn_1_8_7  # noqa: E402
from h3_stochastic_soft_snell import BLOCK_PARAMS_PER_H2, GUARD_MARGIN, HW  # noqa: E402

BLOCK_M, BLOCK_N, BLOCK_K, STAGES = 128, 128, 64, 2
# MODEL constants: CTA-exit cost per wave, one L2 look-back hop per wave, rows sharing one weight-panel HBM read
# (GROUP_M = 8 swizzle x 128-row tiles), scan/select/gather at memcpy speed (CUB, Merrill-Garland NVR-2016-002)
HW9 = dict(num_sm=132, block_n=128, cta_exit_s=5e-7, lookback_s=1e-6, l2_rows=1024, copy_eff=0.9)
STATE_BYTES = {"f187": 2, "f32": 4, "f64": 8}
PAD = 0.0                      # masked tile rows (tests poison with NaN: valid rows must not change)


def sram_bytes(bm=BLOCK_M, bn=BLOCK_N, bk=BLOCK_K, stages=STAGES):
    """(1,8,7) A/B operand stages + binary32 accumulator per CTA."""
    return stages * (bm * bk + bk * bn) * 2 + bm * bn * 4


assert sram_bytes() <= 192 * 1024     # 128 KiB


def _fmt(mode):
    if mode == "f64":
        return np.float64, lambda v: np.asarray(v, np.float64)
    if mode == "f32":
        return np.float32, lambda v: np.asarray(v, np.float32)
    return np.float32, rn_1_8_7                                         # "f187": storage + operand cast


def _mma(acc, a, b):
    """acc + a @ b with a fixed sequential k order per output element, as an MMA unit does.  The order does not
    depend on the row's position in the tile; (1,8,7) x (1,8,7) products are exact in binary32."""
    return np.add.accumulate(np.concatenate([acc[:, None], a[:, :, None] * b[None]], 1), 1)[:, -1]


def gemm_tile(a, w, bn=BLOCK_N, bk=BLOCK_K):
    """(BM, K) x (K, Nc): for n0 in BLOCK_N { acc = 0; for k0 in BLOCK_K { acc = mma(acc, A[:, k0], W[k0, n0]) } }."""
    out = np.empty((a.shape[0], w.shape[1]), a.dtype)
    for n0 in range(0, w.shape[1], bn):
        acc = np.zeros((a.shape[0], min(bn, w.shape[1] - n0)), a.dtype)
        for k0 in range(0, a.shape[1], bk):
            acc = _mma(acc, a[:, k0:k0 + bk], w[k0:k0 + bk, n0:n0 + bn])
        out[:, n0:n0 + bn] = acc
    return out


def residual_tile(xt, valid, blk, gw, mode, bn=BLOCK_N, bk=BLOCK_K, **_):
    """Toy residual block on one (BM, H) tile: h = st(tanh(x W1 + b1)), y = st(x + h W2 + b2), gate logit y . w_g.
    Hardware runs K1/K2 on 2-D grids (row tile x BLOCK_N column tile) with this per-tile arithmetic; the gate
    partials of the column tiles are summed in K3 in fixed column order.  `valid` and the kwargs launch_rows (M of
    the GEMM), row_ids, slots (buffer positions), depth are unused: row-deterministic, batch-invariant.  An SR
    variant must key its noise on (seed, row_ids, depth, column), never on slots."""
    st = _fmt(mode)[1]
    W1, b1, W2, b2 = blk
    h = st(np.tanh(gemm_tile(xt, W1, bn, bk) + b1))
    y = st(xt + (gemm_tile(h, W2, bn, bk) + b2))
    return y, gemm_tile(y, gw[:, None], bn, bk)[:, 0]


def _uniform(ids, l, seed):
    """Counter-based U[0,1) keyed by (row id, depth, seed) (splitmix64).  Never keyed by tile position."""
    z = ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64((l * 0xBF58476D1CE4E5B9 + seed) % 2 ** 64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return ((z ^ (z >> np.uint64(31))) >> np.uint64(11)).astype(np.float64) * 2.0 ** -53


def halt_rule(logit, ids, l, gb, seed):
    """Halt after depth l: logit + b_l > 0 (seed None), else u(id, l) < sigmoid(logit + b_l)."""
    z = logit + gb[l - 1]
    if seed is None:
        return z > 0
    with np.errstate(over="ignore", invalid="ignore"):
        return _uniform(ids, l, seed) < 1 / (1 + np.exp(-z.astype(np.float64)))


def run_adaptive_depth(x, blocks, gate, P, BLOCK_M=BLOCK_M, compact=True, mode="f187", scan="lookback",
                       bn=BLOCK_N, bk=BLOCK_K, tile_fn=None, wave=4):
    """x (N, H); blocks: list of (W1 (H,F), b1 (F,), W2 (F,H), b2 (H,)), block l uses blocks[(l-1) % len];
    gate = (w_g (H,), b (P,), seed | None).  mode "f187" | "f32" | "f64".  Returns (out (N, H) in original row
    order, halting depth (N,) in 1..P, stats with per-depth tiles run, rows moved and compacted ids)."""
    dt, st = _fmt(mode)
    N, H = x.shape
    bm, T = BLOCK_M, -(-N // BLOCK_M)
    blocks = [tuple(st(w) if np.ndim(w) == 2 else np.asarray(w, dt) for w in b) for b in blocks]
    gw, gb, seed = st(gate[0]), np.asarray(gate[1], dt), gate[2]
    tile_fn = tile_fn or residual_tile
    out = st(x).copy()                                          # original row order, K2 scatters here
    X, ID = [out.copy(), np.empty_like(out)], [np.arange(N), np.zeros(N, np.int64)]   # ping-pong
    cnt = np.zeros(P + 2, np.int64)                             # device survivor counts, one slot per depth
    cnt[1] = N
    act, depth = np.ones(N, bool), np.full(N, P)
    stats = dict(tiles=np.zeros(P + 1, int), moved=np.zeros(P + 1, int), ids=[])

    def rows(t, l):                                             # tile row indices, validity, original row ids
        r = t * bm + np.arange(bm)
        rc = np.minimum(r, N - 1)
        if compact:
            return rc, r < cnt[l], ID[(l - 1) % 2][rc]
        return rc, (r < N) & act[rc], rc

    for l in range(1, P + 1):                                   # host loop: launches only, never reads cnt
        cur, nxt, blk = (l - 1) % 2, l % 2, blocks[(l - 1) % len(blocks)]
        logit = np.zeros((T, bm), dt)
        for t in range(T):                                      # ---- K1 + K2 (grid T x ceil(H/BLOCK_N))
            rc, valid, ids = rows(t, l)
            if (compact and t * bm >= cnt[l]) or not valid.any():
                continue                                        # device-side exit, no host sync
            src = X[cur][rc] if compact else out[rc]
            xt = np.where(valid[:, None], src, dt(PAD))
            y, logit[t] = tile_fn(xt, valid, blk, gw, mode, bn, bk, launch_rows=cnt[l] if compact else N,
                                  row_ids=ids, slots=rc, depth=l)
            out[ids[valid]] = y[valid]                          # epilogue scatter, original row order
            stats["tiles"][l] += 1
        if l == P:
            break
        flags, agg = {}, np.zeros(T, np.int64)
        for t in range(T):                                      # ---- K3 phase 1: gate, flags, local scan
            rc, valid, ids = rows(t, l)
            if (compact and t * bm >= cnt[l]) or not valid.any():
                continue
            hlt = valid & halt_rule(logit[t], ids, l, gb, seed)
            depth[ids[hlt]] = l
            if not compact:
                act[ids[hlt]] = False                           # in place, masked
                continue
            c = valid & ~hlt
            flags[t], agg[t] = (c, np.cumsum(c) - c), c.sum()
        if not compact:
            continue
        off, inc, status = np.zeros(T, np.int64), np.zeros(T, np.int64), np.zeros(T, np.int8)
        if scan == "lookback":                                  # waves of `wave` resident CTAs, worst-case order
            status[list(flags)] = 1                             # every active tile published its aggregate
            for w0 in range(0, T, wave):
                for t in range(min(w0 + wave, T) - 1, w0 - 1, -1):
                    if t not in flags:
                        continue
                    j, ex = t - 1, 0
                    while j >= 0 and status[j] == 1:            # aggregate: add, keep walking back
                        ex, j = ex + agg[j], j - 1
                    off[t] = ex + (inc[j] if j >= 0 and status[j] == 2 else 0)
                    inc[t], status[t] = off[t] + agg[t], 2
        else:                                                   # two-level: one block scans the T tile sums
            off = np.cumsum(agg) - agg
            inc = off + agg
        for t in flags:                                         # ---- gather (K3 phase 2 / K3c)
            rc, valid, ids = rows(t, l)
            c, e = flags[t]
            dst = off[t] + e[c]
            X[nxt][dst], ID[nxt][dst] = out[ids[c]], ids[c]     # bitwise copy
            stats["moved"][l] += c.sum()
            if (t + 1) * bm >= cnt[l]:
                cnt[l + 1] = inc[t]                             # last active tile publishes the count
        stats["ids"].append(ID[nxt][:cnt[l + 1]].copy())
    return out, depth, stats


def _law_counts(N, P, bm, q, depths):
    """Per-depth active rows n_l and tiles with >= 1 active row U_l (in place): exact from realised depths, else
    expected under i.i.d. rows with stop law q ((P,) or (N, P))."""
    T = -(-N // bm)
    if depths is not None:
        d = np.r_[np.asarray(depths), np.zeros(T * bm - N, int)].reshape(T, bm)
        lv = np.arange(1, P + 1)[:, None, None]
        return (d[None] >= lv).sum((1, 2)).astype(float), (d[None] >= lv).any(2).sum(1).astype(float)
    q = np.asarray(q, np.float64).reshape(-1, P).mean(0)
    R = np.minimum(np.flip(np.cumsum(np.flip(q / q.sum()))), 1.0)
    return N * R, T * -np.expm1(bm * np.log1p(-np.minimum(R, 1 - 1e-16)))


def compaction_cost_model(N, H, P, q=None, hw=None, depths=None, BLOCK_M=None, state_bytes=2):
    """Roofline MODEL (H3 HW constants + HW9) for each depth: fixed depth, halting in place, halting with
    compaction.  Block: T_B(rows) = max(24 H^2 rows / F, 24 H^2 ceil(rows / l2_rows) / BW) + launch, rows padded
    to BLOCK_M.  The weight floor: any launch with >= 1 row reads all (1,8,7) weights, so below F/BW ~ 295 rows the
    block is WEIGHT-BOUND and compaction saves ~0.  Exiting CTAs cost cta_exit_s per wave.  Gate: 2H flops/row +
    partials 8 ncol B/row + 1 launch.  Compaction at memcpy speed (BW copy_eff), gate after depths 1..P-1: ids 4 B/row
    in, gather 2 s H + 4 B per survivor, status 16 B/tile, one look-back hop per wave; two_level adds flags 8 B/row,
    tile sums 8T B and 2 launches."""
    hw = dict(HW, **HW9, **(hw or {}))
    bm, F, BW, L = BLOCK_M or hw["block_m"], hw["peak_flops"], hw["hbm_bw"], hw["launch_s"]
    CB = BW * hw["copy_eff"]
    T, ncol, fl = -(-N // bm), -(-H // hw["block_n"]), 2 * BLOCK_PARAMS_PER_H2 * H * H
    n, U = _law_counts(N, P, bm, q, depths)
    A = np.ceil(n / bm - 1e-9)                                  # compacted active tiles; pad = A bm - n < bm

    def TB(tiles):
        return np.maximum(fl * tiles * bm / F, fl * np.ceil(tiles * bm / hw["l2_rows"]) / BW) + L

    def exit_s(tiles):                                          # 2 GEMM kernels x ncol column tiles each
        return np.ceil(2 * (T - tiles) * ncol / hw["num_sm"]) * hw["cta_exit_s"]

    g = np.arange(P) < P - 1                                    # gate after depths 1..P-1
    n1 = np.r_[n[1:], 0.0]
    gate_c = g * (2 * H * n / F + 8 * ncol * A * bm / BW + L)
    gate_u = g * (2 * H * n / F + 8 * ncol * U * bm / BW + L)
    moved = 4 * A * bm + (2 * state_bytes * H + 4) * n1 + 16 * A
    move = g * (moved / CB + np.ceil(A / hw["num_sm"]) * hw["lookback_s"])
    two = g * ((8 * A * bm + 8 * T) / CB + 2 * L)
    t_fixed = P * float(TB(T))
    t_inpl = float(np.sum(TB(U) + exit_s(U) + gate_u))
    t_lb = float(np.sum(TB(A) + exit_s(A) + gate_c + move))
    wb = fl * A * bm / F < fl * np.ceil(A * bm / hw["l2_rows"]) / BW            # weight-bound depths (compacted)
    return dict(n=n, tiles_compact=A, tiles_inplace=U, pad_rows=A * bm - n, t_fixed=t_fixed, t_inplace=t_inpl,
                weight_bound_depths=int(np.sum(wb & (A > 0))),
                t_compact_lookback=t_lb, t_compact_two_level=t_lb + float(np.sum(two)),
                work_saved=float(np.sum(TB(U) + exit_s(U) - TB(A) - exit_s(A))),
                compaction_overhead=float(np.sum(gate_c - gate_u + move)),
                bytes_moved=float(np.sum(g * moved)))


def plan(N, H, P, q=None, depths=None, hw=None, BLOCK_M=None, state_bytes=2):
    """Guard.  Compaction pays iff work_saved > compaction_overhead (the scan, gather, look-back and launch cost).
    Halting runs only if the best mode is below (1 - GUARD_MARGIN) of t_fixed: never regresses.  q assumes i.i.d.
    rows; rows packed by length / document: pass depths= of a calibration batch in production row order."""
    m = compaction_cost_model(N, H, P, q, hw, depths, BLOCK_M, state_bytes)
    cand = {"inplace": m["t_inplace"], "compact_lookback": m["t_compact_lookback"],
            "compact_two_level": m["t_compact_two_level"]}
    best = min(cand, key=cand.get)
    use = cand[best] < (1 - GUARD_MARGIN) * m["t_fixed"]
    choice = best if use else "fixed"
    t = cand[best] if use else m["t_fixed"]
    return dict(choice=choice, compact=choice.startswith("compact"), speedup=m["t_fixed"] / t,
                raw_speedup=m["t_fixed"] / m["t_compact_lookback"],
                compaction_pays=m["work_saved"] > m["compaction_overhead"], model=m)
