"""D7 drop-in: fused active-row softcapped linear cross-entropy, selective log-prob + entropy, sharded LSE.

Logits z = tau*tanh((h W^T + b)/tau) (tau=None: plain linear), h [N,H], W [M,H] (one row per outcome), b [M].
Never materialises [N, M]: row tile (BT) x outcome tile (BV, split into MMA sub-tiles) x hidden tile (BH).
Per-row monoid state (m, s', t, zy, zs): EXCESS mass s' = s - 1 = sum_{i != one argmax} e^{z_i-m} and CENTRED
t = sum e^{z-m}(z-m) <= 0 (d3-theorist spec item 2; KILL-D7-4).  Merge (L = larger m, S = smaller, select):
    r = e^{m_S-m_L}, s' = s'_L + r(1+s'_S), t = t_L + r(t_S + (1+s'_S)(m_S-m_L)), zy, zs add.
    ls = log1p(s'), logp_y = (zy - m) - ls, H = ls + (-t)/(1+s') (no cancellation), E_p z = m + t/(1+s').
Backward (one sweep; recompute u or read the staged pre-cap [BT, M] tile):  with e_i = (z_i - m) - ls = log p_i,
    dz_i = g_lp (1[i=y] - p_i) - g_H p_i (z_i - E_p z) + g_mean  (1 - p_y = -expm1(e_y): relative-accurate small CE),
    du = dz sech^2(u/tau) from the PRE-cap u (KILL-D7-3; overflow-free odd tanh),
    hbar += du W,  Wbar += du^T h,  bbar += sum_rows du.          (CE: g_lp = -scale, g_H = g_mean = 0)
Shards (P_shard): shard s owns outcomes [lo_s, hi_s); forward collective (m, s, zy) = 3 scalars/row (+t for
entropy); hbar needs an all-reduce of H scalars/row; Wbar, bbar stay local.
Rank-1 mean collapse (exact for PRE-softcap logits only): mean_i u_i = wbar.h + mean(b), wbar = mean_i W_i.

    loss, gh, gW, gb = fused_ce(h, W, b, target, tau=30.0, prec="bf16")      # target -1 = inactive row
    out = logprob_entropy(h, W, b, target, tau);  gh, gW, gb = logprob_entropy_bwd(..., out, g_lp, g_H)
    loss, gh, gW, gb, wire = sharded_ce(h, W, b, target, P_shard=4, tau=30.0)
"""
from __future__ import annotations

import numpy as np

BT, BV, BH = 64, 1024, 128          # row tile, outcome tile (LSE / shard granularity), hidden tile
BVS_F, BVS_B = 256, 128             # MMA sub-tiles of a V tile: forward / backward nest
M_SEED = -1e30                      # finite running-max seed: monoid stays branch-free on empty tiles
STAGE_BUDGET = 256 << 20            # guard: stage z of one row tile ([BT, M] fp32) iff it fits -> no recompute


def sram_bytes(op=2, acc=4):
    """Per-tile working set in bytes (bf16 operands, fp32 accumulators, no double buffering)."""
    fwd = BT * BH * op + BVS_F * BH * op + BT * BVS_F * acc + BVS_F * acc + BT * 5 * acc
    bwd = BT * BVS_B * op + BT * BH * op + BVS_B * BH * op + BT * BH * acc + BVS_B * BH * acc + BVS_B * acc + BT * 5 * acc
    return {"fwd": fwd, "bwd": bwd, "limit": 192 * 1024}   # 149760 B = 146.25 KiB, 165632 B = 161.75 KiB


def rn_1_8_7(x):
    """Round-to-nearest-even to (1,8,7), returned as float32 (bit-identical to verify/float_formats.py)."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((b + (np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1)))) & np.uint32(0xFFFF0000)).view(np.float32)
    return np.where(np.isnan(b.view(np.float32)), np.float32(np.nan), r)


class _Prec:
    def __init__(self, prec):
        assert prec in ("fp64", "bf16")
        self.bf = prec == "bf16"
        self.acc = np.float32 if self.bf else np.float64

    def op(self, x):                       # MMA operand cast
        return rn_1_8_7(x) if self.bf else np.asarray(x, np.float64)


def _logits(hT, W, b, s0, s1, P):
    """PRE-cap logits u of one sub-tile.  Ragged last tile (KILL-D7-1): only the s1 - s0 valid columns exist, which
    is exactly z := -inf AFTER the softcap for padding columns (never fill 0, never mask before the cap)."""
    acc = np.zeros((hT.shape[0], s1 - s0), P.acc)
    for k0 in range(0, W.shape[1], BH):                       # hidden tiles, fp32 (or fp64) accumulation
        acc += P.op(hT[:, k0:k0 + BH]) @ P.op(W[s0:s1, k0:k0 + BH]).T
    return acc + P.op(b[s0:s1])


def _cap(u, tau):
    """(z, dz/du): odd overflow-free tanh and sech^2 from the pre-cap u (KILL-D7-3)."""
    if tau is None:
        return u, None
    a = np.abs(u / tau)
    e = np.exp(-2 * a)
    return tau * np.sign(u) * (-np.expm1(-2 * a)) / (1 + e), 4 * e / (1 + e) ** 2


def _local(z, yT, col0):
    m = z.max(axis=1)
    m = np.where(np.isfinite(m), m, M_SEED)                    # all -inf tile (vocab-masked shard) == seed
    d = z - m[:, None]
    e = np.exp(d)
    hit = (col0 + np.arange(z.shape[1]))[None, :] == yT[:, None]          # branch-free target gather
    sx = np.where(d < 0, e, 0).sum(1) + ((d == 0).sum(1) - 1)             # excess mass: one argmax excluded
    return np.stack([m, sx, (e * np.where(e > 0, d, 0)).sum(1), np.where(hit, z, 0).sum(1), z.sum(1)], axis=1)


def _merge(a, b):
    big = (a[:, 0] >= b[:, 0])[:, None]
    L, S = np.where(big, a, b), np.where(big, b, a)            # select, no branch; seed = (M_SEED, -1, 0, 0, 0)
    r = np.exp(S[:, 0] - L[:, 0])
    out = a + b
    out[:, 0] = L[:, 0]
    out[:, 1] = L[:, 1] + r * (1 + S[:, 1])
    out[:, 2] = L[:, 2] + r * (S[:, 2] + (1 + S[:, 1]) * (S[:, 0] - L[:, 0]))
    return out


def _seed(n, P):
    st = np.zeros((n, 5), P.acc)
    st[:, 0], st[:, 1] = M_SEED, -1.0
    return st


def _tile_stats(hT, yT, W, b, tau, P, col0, Z):
    st = _seed(hT.shape[0], P)
    Mloc = W.shape[0]
    for v0 in range(0, Mloc, BV):                                  # outcome tiles (ragged last tile)
        for s0 in range(v0, min(v0 + BV, Mloc), BVS_F):            # MMA sub-tiles
            s1 = min(s0 + BVS_F, v0 + BV, Mloc)
            u = _logits(hT, W, b, s0, s1, P)
            if Z is not None:
                Z[:, s0:s1] = u                                    # stage the PRE-cap logits
            st = _merge(st, _local(_cap(u, tau)[0], yT, col0 + s0))
    return st


def _tile_grads(hT, yT, W, b, tau, P, R, coef, gh, gW, gb, col0, Z):
    Mloc = W.shape[0]
    for v0 in range(0, Mloc, BV):
        for s0 in range(v0, min(v0 + BV, Mloc), BVS_B):
            s1 = min(s0 + BVS_B, v0 + BV, Mloc)
            z, jac = _cap(Z[:, s0:s1] if Z is not None else _logits(hT, W, b, s0, s1, P), tau)
            d = z - R["m"][:, None]
            e = d - R["ls"][:, None]                               # log p_i
            p = np.exp(e)
            hit = (col0 + np.arange(s0, s1))[None, :] == yT[:, None]
            a = np.where(hit, -np.expm1(e), -p)                    # 1[i=y] - p_i
            ent = p * np.where(p > 0, d - R["tos"][:, None], 0)  # p_i (z_i - E_p z); 0 on -inf logits
            dz = coef[:, 0:1] * a - coef[:, 1:2] * ent + coef[:, 2:3]
            du = dz if jac is None else dz * jac
            gb[s0:s1] += du.sum(axis=0)
            dq = P.op(du)
            for k0 in range(0, W.shape[1], BH):
                gh[:, k0:k0 + BH] += dq @ P.op(W[s0:s1, k0:k0 + BH])
                gW[s0:s1, k0:k0 + BH] += dq.T @ P.op(hT[:, k0:k0 + BH])


def _finalise(st):
    ls, tos = np.log1p(st[:, 1]), st[:, 2] / (1 + st[:, 1])
    return {"m": st[:, 0], "ls": ls, "tos": tos, "logp": (st[:, 3] - st[:, 0]) - ls, "ent": ls - tos, "zsum": st[:, 4]}


def _run(h, W, b, target, tau, prec, coef_fn=None, bounds=None, stage=None, saved=None):
    """Driver: active-row compaction (host, before the loops), per row tile: shard-local stats ->
    collective merge -> finalise -> per-shard grads -> hbar reduction.  Returns rows, grads."""
    P = _Prec(prec)
    target = np.asarray(target)
    N, H = h.shape
    M = W.shape[0]
    bounds = [0, M] if bounds is None else list(bounds)
    act = np.nonzero(target != -1)[0]
    hA, yA, nA = h[act], target[act], act.size
    stage = (BT * (max(np.diff(bounds)) if M else 0) * 4 <= STAGE_BUDGET) if stage is None else stage
    rows = {k: np.zeros(nA, P.acc) for k in ("m", "ls", "tos", "logp", "ent", "zsum")}
    gh = np.zeros((nA, H), P.acc)
    gW, gb = np.zeros((M, H), P.acc), np.zeros(M, P.acc)
    sh = list(zip(bounds[:-1], bounds[1:]))
    for r0 in range(0, nA, BT):
        hT, yT, n = hA[r0:r0 + BT], yA[r0:r0 + BT], min(BT, nA - r0)
        Zs = [np.empty((n, hi - lo), P.acc) if (stage and saved is None) else None for lo, hi in sh]
        if saved is None:
            st = _seed(n, P)
            for (lo, hi), Z in zip(sh, Zs):                        # collective: (m, s[, t], zy) per row
                st = _merge(st, _tile_stats(hT, yT, W[lo:hi], b[lo:hi], tau, P, lo, Z))
            for k, v in _finalise(st).items():
                rows[k][r0:r0 + n] = v
        else:
            for k in ("m", "ls", "tos"):
                rows[k][r0:r0 + n] = saved[k][r0:r0 + n]
        if coef_fn is None:
            continue
        coef = np.asarray(coef_fn(r0, n, rows, nA), P.acc)
        for (lo, hi), Z in zip(sh, Zs):                            # shard-local grads; hbar partials summed
            ghs = np.zeros((n, H), P.acc)
            _tile_grads(hT, yT, W[lo:hi], b[lo:hi], tau, P, {k: v[r0:r0 + n] for k, v in rows.items()},
                        coef, ghs, gW[lo:hi], gb[lo:hi], lo, Z)
            gh[r0:r0 + n] += ghs
    full = np.zeros((N, H), P.acc)
    full[act] = gh
    return act, rows, full, gW, gb


def fused_ce(h, W, b, target, tau=30.0, prec="fp64", reduction="mean", bounds=None, stage=None, mean_pen=0.0):
    """Active-row softcapped CE, loss and in-place grads (hbar, Wbar, bbar).  Rows with target -1 are removed by a
    stream compaction BEFORE the tile loops (KILL-D7-2: never gathered, NaN/inf hidden states cannot leak, no -1
    index); reduction 'mean' divides by max(n_active, 1), so an all-masked batch gives loss 0 and zero grads.
    mean_pen = lam adds lam*(mean_i z_i)^2 per row on the SOFTCAPPED logits: no collapse exists there; it
    costs +1 statistic (zs) in the same sweep / collective and +1 term per element, no extra GEMM."""
    nA, M = int(np.sum(np.asarray(target) != -1)), W.shape[0]
    scale = 1.0 / max(nA, 1) if reduction == "mean" else 1.0

    def coef(r0, n, rows, nA_):
        c = np.zeros((n, 3))
        c[:, 0] = -scale                                           # d(-logp_y)
        if mean_pen:                                               # static flag: avoids 0 * (-inf) on masked vocab
            c[:, 2] = scale * 2.0 * mean_pen * rows["zsum"][r0:r0 + n] / M ** 2
        return c
    act, rows, gh, gW, gb = _run(h, W, b, target, tau, prec, coef, bounds, stage)
    pen = mean_pen * np.sum((rows["zsum"] / max(M, 1)) ** 2) if mean_pen else 0.0
    return (-rows["logp"].sum() + pen) * scale, gh, gW, gb


def sharded_ce(h, W, b, target, P_shard=4, tau=30.0, prec="fp64", bounds=None):
    """Column(outcome)-sharded CE: same result as fused_ce; wire = scalars per row per shard."""
    M, H = W.shape
    bounds = [(s * M) // P_shard for s in range(P_shard + 1)] if bounds is None else bounds
    out = fused_ce(h, W, b, target, tau, prec, bounds=bounds)
    wire = {"fwd_collective_k": 3, "bwd_hbar_k": H, "rounds": 2, "P": len(bounds) - 1}   # (m, s, zy); hbar
    return (*out, wire)


def logprob_entropy(h, W, b, target, tau=30.0, prec="fp64", bounds=None):
    """Single pass: selected log p_y and Shannon entropy H(p) per row (inactive rows -> 0); saves (m, ls, tos)."""
    act, rows, *_ = _run(h, W, b, target, tau, prec, None, bounds, stage=False)
    N = len(target)
    out = {k: np.zeros(N, rows[k].dtype) for k in ("logp", "ent")}
    for k in out:
        out[k][act] = rows[k]
    out["saved"] = {k: rows[k] for k in ("m", "ls", "tos")}
    return out


def logprob_entropy_bwd(h, W, b, target, tau, fwd, g_lp, g_H, prec="fp64", bounds=None):
    """Exact backward of (logp_y, H) given per-row cotangents g_lp, g_H [N]: one recompute sweep."""
    act = np.nonzero(np.asarray(target) != -1)[0]
    gl, gH = np.asarray(g_lp)[act], np.asarray(g_H)[act]

    def coef(r0, n, rows, nA):
        return np.stack([gl[r0:r0 + n], gH[r0:r0 + n], np.zeros(n)], axis=1)
    _, _, gh, gW, gb = _run(h, W, b, target, tau, prec, coef, bounds, stage=False, saved=fwd["saved"])
    return gh, gW, gb


def mean_collapse(h, W, b, lam=1.0, W_shards=None):
    """Rank-1 collapse of lam * (mean_i u_i)^2, u = h W^T + b (PRE-softcap only, exact): O(N H) per step.
    wbar = (1/M) sum_i W_i is one H-vector (sharded: all-reduce of H scalars per W update, 0 per row).
    Returns value [N], hbar [N,H], Wbar as the rank-1 factor g (Wbar = (1/M) 1 g^T), bbar (= c * 1, scalar c)."""
    M = W.shape[0]
    wsum = sum(Ws.sum(axis=0) for Ws in W_shards) if W_shards is not None else W.sum(axis=0)
    wbar, bbar = wsum / M, b.sum() / M
    mu = h @ wbar + bbar
    g = 2.0 * lam * mu
    return lam * mu ** 2, g[:, None] * wbar[None, :], g @ h, g.sum() / M


def plan(N, M, H, P_shard=1, stage_budget=STAGE_BUDGET):
    """Crossover guard.  Staged path = the naive materialised path's 6NMH FLOPs with BT*M*4 bytes of buffer
    (never a regression, N = 1024 included); recompute path (8NMH) only if one row tile cannot be staged."""
    stage = BT * (M // P_shard) * 4 <= stage_budget
    flops = (6 if stage else 8) * N * M * H
    return {"stage": stage, "flops": flops, "naive_flops": 6 * N * M * H,
            "workspace_bytes": BT * (M // P_shard) * 4 if stage else 0, "naive_workspace_bytes": 4 * N * M}
