"""D8: numerically stable top-K distillation head inside the fused softcapped head (tiles and helpers of impl/d7).

Student logits z = tau*tanh((h W^T + b)/tau), streamed over vocab tiles, never materialised as [N, M] (one row tile of
pre-cap logits is staged when it fits D7's STAGE_BUDGET, so the backward does not recompute them: D7's MAC count).
Teacher oracle per row: top-K indices I, logits y_I, log Z_q, log Z_tail^q (eps = exp(log Z_tail^q - log Z_q), never
1 - sum_I q_i). Loss: bucket KL(q || p) over the K + 1 cells (THM-D2) as sum_c Q_c phi(t_c), phi(t) = expm1(t) - t,
t_c = log P_c - log Q_c, evaluated in the CENTRED form (Barron et al. Eq. 9 lifted to K + 1 cells): delta_i = z_i - y_i,
delta_T = lse_T - log Z_tail^q, d = delta - sum_c Q_c delta_c, t = d - log1p((S_Q - 1) + sum_c Q_c expm1(d_c)); when a
centred exponent could overflow (d > EXP_SAFE) the same normaliser is taken as lse - log Z_q - mu (log-ratio form).
Large ratios use Q phi(t) = (P - Q) - Q t; cells with Q_c = 0 contribute their limit P_c. The student tail log-sum lse_T
has its own running max (no underflow). The loss is the exact function of the wire values; its cotangent is
S_Q p_j - qhat_j (S_Q = sum of the wire Q, 1 up to rounding). Inactive rows (weight 0, or an I row of -1) are skipped.

    loss, gh, gW, gb, rows = topk_kd(h, W, b, I, yI, logZq, logZtq, tau=30.0, prec="bf16")
"""
import numpy as np

from d7_fused_head_kernels import BH, BV, BVS_B, BVS_F, STAGE_BUDGET, _cap, _logits, _Prec

SRAM_LIMIT = 192 * 1024
EXP_SAFE = 80.0               # centred form iff every centred exponent <= 80 (binary32 exp overflows at 88.7)


def sram_bytes(K, BT=64, op=2, acc=4):
    """Per-program bytes: D7 tile terms (row tile BT) + D8 per-row state: K int32 indices, (m, s, m_T, s_T), z_I[K] in
    pass 1; K indices, (lse, lse_T, S_Q, Q_T, t_T), c_I[K] in pass 2."""
    fwd = BT * BH * op + BVS_F * BH * op + BT * BVS_F * acc + BVS_F * acc + BT * (4 + 2 * K) * 4
    bwd = (BT * BVS_B * op + BT * BH * op + BVS_B * BH * op + BT * BH * acc + BVS_B * BH * acc + BVS_B * acc
           + BT * (5 + 2 * K) * 4)
    return dict(fwd=fwd, bwd=bwd, limit=SRAM_LIMIT, BT=BT)


def row_tile(K):
    """Largest row tile in {64, 32, 16} whose programs fit SRAM_LIMIT (K = 128 -> 32 rows)."""
    for BT in (64, 32, 16):
        if max(sram_bytes(K, BT)["fwd"], sram_bytes(K, BT)["bwd"]) <= SRAM_LIMIT:
            return BT
    raise ValueError("K too large for the per-program SRAM budget (row tile 16)")


def _check(I, M):
    I = np.asarray(I)
    if I.ndim != 2:
        raise ValueError("I must be an (N, K) array")
    act = ~np.all(I == -1, axis=1)                                     # a row of -1 marks an inactive row
    J = I[act]
    if np.any(J < 0) or np.any(J >= M):
        raise ValueError("I entries must be vocabulary indices in [0, M) (or a whole row of -1: inactive)")
    srt = np.sort(J, 1)
    if np.any(srt[:, 1:] == srt[:, :-1]):
        raise ValueError("top-K indices must be distinct within a row")
    return I, act


def _pass1(hT, IT, W, b, tau, P, Z):
    """Online LSE of all logits (m, s) and of the tail (mT, sT, own running max), gathered z_I; stages pre-cap u in Z.
    Tile sums in the engine precision; the per-row merge chain (s, sT, rescales) in binary64 (PREC-W3 D8.1: binary32
    merges swamp small tile sums, up to 112 u32 at M = 262144; binary64 per-row scalars: <= 1.2 u32, O(tiles) flops)."""
    n, K = IT.shape
    M = W.shape[0]
    m, mT = np.full(n, -np.inf, P.acc), np.full(n, -np.inf, P.acc)
    s, sT, zI = np.zeros(n), np.zeros(n), np.zeros((n, K), P.acc)
    for v0 in range(0, M, BV):
        for s0 in range(v0, min(v0 + BV, M), BVS_F):
            s1 = min(s0 + BVS_F, v0 + BV, M)
            u = _logits(hT, W, b, s0, s1, P)
            if Z is not None:
                Z[:, s0:s1] = u
            z = _cap(u, tau)[0].astype(P.acc)
            hit = np.arange(s0, s1)[None, :, None] == IT[:, None, :]          # (n, w, K) membership
            zI += np.where(hit, z[:, :, None], 0).sum(1)
            for mm, ss, zz in ((m, s, z), (mT, sT, np.where(hit.any(2), -np.inf, z))):
                mn = np.maximum(mm, zz.max(1))
                ok = np.isfinite(mn)
                with np.errstate(invalid="ignore"):
                    ss[:] = np.where(ok, ss * np.exp(mm.astype(np.float64) - np.where(ok, mn, 0))
                                     + np.exp(zz - np.where(ok, mn, 0)[:, None]).sum(1, dtype=P.acc), ss)
                mm[:] = mn
    return m, s, mT, sT, zI


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _cells(zI, yI, lZq, lZtq, lse, lseT, P):
    """Per-row loss and backward coefficients: c_I[K] (= S_Q p_i - q_i) and the tail's (S_Q, Q_T, t_T)."""
    zc, yc = np.concatenate([zI, lseT[:, None]], 1), np.concatenate([yI, lZtq[:, None]], 1)
    logQ = yc - lZq[:, None]
    Q = np.exp(logQ)
    pos = Q > 0
    present = np.concatenate([np.ones_like(zI, bool), np.isfinite(lseT)[:, None]], 1)
    use, zero = pos & present, present & ~pos                         # zero: a student cell the teacher gives 0
    delta = np.where(use, zc - yc, 0)
    mu = np.where(use, Q * delta, 0).sum(1)
    d = delta - mu[:, None]
    ez = zc - lZq[:, None] - mu[:, None]                              # Q_c = 0 cells: Q_c e^{d_c} -> e^{z_c - log Z_q - mu}
    safe = np.where(use, d, np.where(zero, ez, -np.inf)).max(1) <= EXP_SAFE
    SQm1 = np.where(pos, Q, 0).astype(np.float64).sum(1) - 1.0        # K + 1 terms in binary64 (compensated on hardware)
    X = (np.where(use, Q * np.expm1(np.where(use, d, 0)), 0).astype(np.float64).sum(1)
         + np.where(zero, np.exp(ez), 0).astype(np.float64).sum(1))
    corr = np.where(safe, np.log1p(SQm1 + X), lse - lZq - mu).astype(P.acc)   # log sum_c Q_c e^{d_c}, two exact forms
    t = np.where(use, d - corr[:, None], 0)
    big = t > 1
    PmQ = np.where(big, np.exp(logQ + t) - Q, Q * np.expm1(np.where(big, 0, t)))   # P_c - Q_c, no overflow
    term = np.where(use, np.where(big, PmQ - Q * t, Q * (np.expm1(np.where(big, 0, t)) - t)),
                    np.where(zero, np.exp(zc - lse[:, None]), 0))
    pI = np.exp(zI - lse[:, None])
    cI = np.where(use[:, :-1], PmQ[:, :-1], 0) + (SQm1[:, None] + np.where(pos[:, :-1], 0, 1)) * pI
    return term.sum(1), cI.astype(P.acc), (1 + SQm1).astype(P.acc), np.where(use[:, -1], Q[:, -1], 0), t[:, -1]


def topk_kd(h, W, b, I, yI, logZq, logZtq, tau=30.0, prec="fp64", weight=None, stage=None):
    """Weighted (default: mean over active rows) bucket KL(q || p) and its gradients (h, W, b)."""
    P = _Prec(prec)
    N, H = h.shape
    M = W.shape[0]
    I, act = _check(I, M)
    K = I.shape[1]
    wt = act / max(1, act.sum()) if weight is None else np.where(act, np.asarray(weight, np.float64), 0.0)
    gh, gW, gb = np.zeros((N, H), P.acc), np.zeros((M, H), P.acc), np.zeros(M, P.acc)
    rows = dict(loss=np.zeros(N), lse=np.zeros(N), logpT=np.zeros(N))
    BT = row_tile(K)
    stage = BT * M * 4 <= STAGE_BUDGET if stage is None else stage
    idx = np.flatnonzero(act & (wt != 0))
    for r0 in range(0, idx.size, BT):                                          # row tiles over the active rows
        rr = idx[r0:r0 + BT]
        hT, IT = h[rr], I[rr]
        Z = np.empty((rr.size, M), P.acc) if stage else None
        m, s, mT, sT, zI = _pass1(hT, IT, W, b, tau, P, Z)
        lse = (m + np.log(s)).astype(P.acc)
        with np.errstate(divide="ignore"):
            lseT = (mT + np.log(sT)).astype(P.acc)                             # -inf iff K = M (no tail)
        loss, cI, SQ, QT, tT = _cells(zI, np.asarray(yI, P.acc)[rr], np.asarray(logZq, P.acc)[rr],
                                      np.asarray(logZtq, P.acc)[rr], lse, lseT, P)
        rows["loss"][rr], rows["lse"][rr], rows["logpT"][rr] = loss, lse, lseT - lse
        w = wt[rr].astype(P.acc)
        f1 = (QT > 0) & (tT >= -1)                                             # tail: p_j (S_Q - e^{-t_T}) form
        for v0 in range(0, M, BV):                                             # pass 2: per-coordinate gradients
            for s0 in range(v0, min(v0 + BV, M), BVS_B):
                s1 = min(s0 + BVS_B, v0 + BV, M)
                z, jac = _cap(Z[:, s0:s1] if stage else _logits(hT, W, b, s0, s1, P), tau)
                hit = np.arange(s0, s1)[None, :, None] == IT[:, None, :]
                with np.errstate(over="ignore", invalid="ignore"):              # tail: S_Q p_j - Q_T p_j / P_T
                    pj = np.exp(z - lse[:, None])
                    tail = np.where(f1[:, None], pj * ((SQ - 1) - np.expm1(-np.where(f1, tT, 0)))[:, None],
                                    SQ[:, None] * pj - np.where(QT > 0, QT, 0)[:, None] * np.exp(z - lseT[:, None]))
                dz = np.where(hit.any(2), np.where(hit, cI[:, None, :], 0).sum(2), tail) * w[:, None]
                du = (dz if jac is None else dz * jac).astype(P.acc)
                gb[s0:s1] += du.sum(0)
                dq = P.op(du)
                for k0 in range(0, H, BH):
                    gh[rr, k0:k0 + BH] += dq @ P.op(W[s0:s1, k0:k0 + BH])
                    gW[s0:s1, k0:k0 + BH] += dq.T @ P.op(hT[:, k0:k0 + BH])
    return float(np.sum(wt * rows["loss"])), gh, gW, gb, rows


def cost(N, M, H, K, train=True, bytes_op=2, stage=None):
    """MACs: the logit GEMM (pass 1) and the h-bar, W-bar GEMMs (pass 2), plus a logit recompute only if one row tile of
    logits cannot be staged (D7's rule, BT*M*4 <= STAGE_BUDGET) -- D7's count. Teacher bytes: dense N*M vs 2K + 2/row."""
    BT = row_tile(K)
    stage = BT * M * 4 <= STAGE_BUDGET if stage is None else stage
    macs = N * M * H * (1 + ((2 if stage else 3) if train else 0))
    return dict(macs=macs, staged=bool(stage), stage_bytes=BT * M * 4 if stage else 0, teacher_dense_bytes=N * M * bytes_op,
                teacher_oracle_bytes=N * (2 * K + 2) * 4, wire_scalars_per_row=2 * K + 2)
