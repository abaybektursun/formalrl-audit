"""Packed gated-bilinear routed bank: tiled forward/backward with lean saved state  --  drop-in (THM-C1).

    y_i = sum_{t: row_t = i} w_t (D_r h_t + d_r),  h_t = phi(G_r x_i + g_r) * (U_r x_i + u_r),  r = op_t
    GU[r] = [G_r; U_r]  (2M x d)      gu[r] = [g_r; u_r]  (2M)      D[r]  (p x M)      dv[r]  (p)

Two GEMMs per bucket forward (K1 packed gate|up, K2 down).  Saved state `lean` = Z = [ZG | ZU] only (2M scalars per
routed entry, minimal for continuous entrywise state, THM-C2 Prop 5.1); phi, phi', H are recomputed inside the backward
tile loop (K3), which overwrites Z by its cotangent in place.  Buckets in `plan_recompute(...)` (exact subset-sum, only
with a state budget) save nothing and re-run K1.  Bias cotangents are CSR segment sums; x_bar an accumulating scatter.
engine=True: every GEMM operand rounded by rn_1_8_7, binary32 accumulators, binary32 state/epilogues;
engine=False: exact binary64.  Routing is COO (rows, ops, w): ragged, repeated (row, op) pairs and w = 0 allowed.
state_dtype="bf187" (THM-C6, lean16): Z saved as rn_1_8_7(Z - b) in 16 bits (half the bytes, 0 FLOPs; y uses the
binary32 Z); hardware K3 writes rn(dZ) in place into the 16-bit buffer, bias column sums fused in its epilogue.
state_dtype="up16"|"auto" (THM-C8, `enc_up`): "up16" keeps ZG exact and rn(ZU - o) in 16 bits (-25% vs lean); "auto"
keeps ZG exact only in buckets whose K1-epilogue gate sums (energy-weighted kappa^2 of phi', phi) exceed KAPPA_GATE^2.

    y, cache = forward(x, rows, ops, w, GU, gu, D, dv, phi="silu", beta=1.0, tau=1.0, engine=False,
                       state_budget_bytes=None, state_dtype="f32")
    g = backward(cache, ybar)   # keys x, w, GU, gu, D, dv; GU/D are length-E lists (None = empty bucket)
"""
from __future__ import annotations

import numpy as np


def rn_1_8_7(x):
    """Round-to-nearest-even binary32 -> (1,8,7) (bit trick, NaN preserved); same as verify/float_formats."""
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    b = x32.view(np.uint32)
    r = ((b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)
    return np.where(np.isnan(x32), np.float32(np.nan), r)


def enc16(z):
    """Saved-state encode (lean16): rn_1_8_7 then keep the top 16 bits (uint16 storage, exact (1,8,7) value)."""
    return (rn_1_8_7(z).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def dec16(s, dt):
    return (s.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(dt)


BM, BN, BK = 128, 128, 64       # tile: bucket rows x packed cols (BN/2 gate + BN/2 up) x reduction chunk
SRAM_BYTES = 192 * 1024         # per-tile working-set cap
OPB, ACCB = 2, 4                # bytes of a (1,8,7) operand / of a binary32 accumulator or state scalar
RECOMPUTE_MIN_ROWS = 256        # roofline guard: N_r < this is weight-stream bound -> not recomputed unless forced
FULL_STATE = False              # `full` (+H) never beats `lean` in the dense case: same GEMM FLOPs, 1.5x bytes
KAPPA_GATE = 1.5                # auto: ZG exact iff some row's rms kappa of phi' or phi (over its M columns) exceeds it


def tile_bytes(bm=BM, bn=BN, bk=BK):
    """Per-tile working set (bytes) of each kernel; every entry must be <= SRAM_BYTES."""
    h = bn // 2                                             # gate (= up) columns per packed tile
    return {
        # X tile + packed W tile + binary32 Z accumulator + rn(H) epilogue tile          (128,128,64): 112 KiB
        "K1_gateup": OPB * (bm * bk + bk * bn) + ACCB * bm * bn + OPB * bm * h,
        # plain GEMM (K2 down, K4 weight cotangent, K5 x_bar): A tile + B tile + acc       (128,128,64):  96 KiB
        "K2_K4_K5": OPB * (bm * bk + bk * bn) + ACCB * bm * bn,
        # Ybar tile + D tile + Hbar0 acc + ZG|ZU state (-> dZ in place) + rn(H) + D_bar partial      152 KiB
        "K3_bwd": OPB * (bm * bk + bk * h) + ACCB * bm * h + ACCB * bm * bn + OPB * bm * h + ACCB * bk * h,
    }


assert max(tile_bytes().values()) <= SRAM_BYTES


def csr(ops, E):
    """Counting-sort CSR buckets: positions order[off[r]:off[r+1]] have op = r (stable, no one-hot)."""
    counts = np.bincount(ops := np.asarray(ops), minlength=E)
    return counts, np.argsort(ops, kind="stable"), np.concatenate([[0], np.cumsum(counts)])


def plan_recompute(counts, row_bytes, budget, min_rows=RECOMPUTE_MIN_ROWS):
    """Buckets NOT saved: min recomputed rows s.t. saved bytes <= budget (exact subset-sum, prefers >= min_rows)."""
    counts = [int(c) for c in counts]
    need = 0 if budget is None else sum(counts) - int(budget) // int(row_bytes)
    if need <= 0:
        return set()
    big = [r for r, c in enumerate(counts) if c >= min_rows]
    for elig in (big, [r for r, c in enumerate(counts) if c > 0]):
        hist = [1]
        for r in elig:
            hist.append(hist[-1] | (hist[-1] << counts[r]))
        reach = hist[-1] >> need
        if reach:
            s, out = need + (reach & -reach).bit_length() - 1, set()
            for k in range(len(elig) - 1, -1, -1):
                if not (hist[k] >> s) & 1:
                    out.add(elig[k])
                    s -= counts[elig[k]]
            return out
    raise ValueError("budget below zero")


def _act(z, a):
    if a["phi"] == "silu":
        v = a["beta"] * z
        e = np.exp(-np.abs(v))
        sg = np.where(v >= 0, 1 / (1 + e), e / (1 + e)).astype(z.dtype)
        return z * sg, sg * (1 + v * (1 - sg))
    t = np.tanh(z / a["tau"])
    e = np.exp(-2 * np.abs(z / a["tau"]))
    return a["tau"] * t, (4 * e / ((1 + e) * (1 + e))).astype(z.dtype)   # sech^2 without the 1 - t^2 cancellation (C1-K1)


def _d2(z, a):
    """phi'' (regime gate only): SiLU beta s(1-s)(2 + v(1-2s)); softcap -(2/tau) tanh(z/tau) phi'."""
    if a["phi"] == "silu":
        s = 0.5 * (1 + np.tanh(a["beta"] * z / 2))
        return a["beta"] * s * (1 - s) * (2 + a["beta"] * z * (1 - 2 * s))
    return -2 / a["tau"] * np.tanh(z / a["tau"]) * _act(z, a)[1]


def _cast(a, eng):
    return rn_1_8_7(a) if eng else np.asarray(a, dtype=np.float64)


def _gemm(A, B, eng):
    """C = A @ B, explicit (BM, BN, BK) tile loops, accumulator tile in the engine dtype (operands pre-cast)."""
    (m, kk), n = A.shape, B.shape[1]
    C = np.empty((m, n), A.dtype)
    for i in range(0, m, BM):
        for j in range(0, n, BN):
            acc = np.zeros((min(BM, m - i), min(BN, n - j)), A.dtype)
            for k in range(0, kk, BK):
                acc += A[i:i + BM, k:k + BK] @ B[k:k + BK, j:j + BN]
            C[i:i + BM, j:j + BN] = acc
    return C


def _pack_perm(M):
    """Row order of the packed operand: tile c holds [G rows j0:j1 ; U rows j0:j1], j0 = c*BN/2."""
    h = BN // 2
    return np.concatenate([np.r_[j:min(j + h, M), M + j:M + min(j + h, M)] for j in range(0, M, h)])


def _k1(Xq, GUr, gur, M, eng, a, want_h, q=None):
    """K1: ONE packed GEMM per tile -> Z = [ZG | ZU] (+ bias, binary32 epilogue), optionally rn-ready H and the per-row
    regime-gate sums q[t] += [|phi'' A zu|^2, |phi' zu|^2, |phi' A zu|^2, |phi zu|^2] over columns, A = ZG - g."""
    perm, h, n, d = _pack_perm(M), BN // 2, Xq.shape[0], Xq.shape[1]
    Wq, b = _cast(GUr[perm], eng).T, np.asarray(gur, Xq.dtype)
    Z, H = np.empty((n, 2 * M), Xq.dtype), (np.empty((n, M), Xq.dtype) if want_h else None)
    for i in range(0, n, BM):
        for j0 in range(0, M, h):
            wdt, c0 = min(h, M - j0), 2 * j0
            acc = np.zeros((min(BM, n - i), 2 * wdt), Xq.dtype)
            for k in range(0, d, BK):
                acc += Xq[i:i + BM, k:k + BK] @ Wq[k:k + BK, c0:c0 + 2 * wdt]
            zg, zu = acc[:, :wdt] + b[j0:j0 + wdt], acc[:, wdt:] + b[M + j0:M + j0 + wdt]
            Z[i:i + BM, j0:j0 + wdt], Z[i:i + BM, M + j0:M + j0 + wdt] = zg, zu
            if want_h:
                f, df = _act(zg, a)
                H[i:i + BM, j0:j0 + wdt] = f * zu
                if q is not None:                              # static flag; data enter only through row sums
                    ag, s2 = acc[:, :wdt], lambda v: np.sum(np.square(v, dtype=np.float64), axis=1)
                    q[i:i + BM] += np.stack([s2(_d2(zg, a) * ag * zu), s2(df * zu), s2(df * ag * zu), s2(f * zu)], 1)
    return Z, H


def forward(x, rows, ops, w, GU, gu, D, dv, phi="silu", beta=1.0, tau=1.0, engine=False,
            state_budget_bytes=None, state_dtype="f32"):
    sd, dt = state_dtype, (np.float32 if engine else np.float64)
    assert sd in ("f32", "bf187", "up16", "auto")
    a, sz = {"phi": phi, "beta": dt(beta), "tau": dt(tau)}, np.dtype(dt).itemsize
    E, M, p, rows, w = len(GU), GU[0].shape[0] // 2, D[0].shape[0], np.asarray(rows), np.asarray(w, dt)
    counts, order, off = csr(ops, E)
    row_b = {"f32": 2 * sz * M, "bf187": 4 * M}.get(sd, (sz + 2) * M)   # auto: worst case (up16) for the planner
    skip = plan_recompute(counts, row_b, state_budget_bytes)
    y, saved, gated, K2 = np.zeros((x.shape[0], p), dt), [None] * E, set(), KAPPA_GATE ** 2
    for r in np.flatnonzero(counts):
        t = order[off[r]:off[r + 1]]
        q = np.zeros((len(t), 4)) if sd == "auto" else None    # per-row sums: w_t and |ybar_t| cancel in each ratio
        Z, H = _k1(_cast(x[rows[t]], engine), GU[r], gu[r], M, engine, a, True, q)
        Y = _gemm(_cast(H, engine), _cast(D[r], engine).T, engine) + np.asarray(dv[r], dt)
        np.add.at(y, rows[t], w[t, None] * Y)                  # accumulating scatter (repeated routes)
        if sd == "up16" or (sd == "auto" and np.any((q[:, 0] > K2 * q[:, 1]) | (q[:, 2] > K2 * q[:, 3]))):
            gated.add(int(r))
        b = np.asarray(gu[r], dt)
        saved[r] = None if r in skip else Z if sd == "f32" else enc16(Z - b) if sd == "bf187" else \
            enc_up(Z, b, M, r in gated)                     # 16-bit states: bias split (C6), up offset (C8)
    cache = dict(x=x, rows=rows, w=w, GU=GU, gu=gu, D=D, dv=dv, a=a, engine=engine, M=M, dt=dt,
                 counts=counts, order=order, off=off, saved=saved, recomputed=skip, gated=gated)
    return y, cache


def backward(c, ybar):
    eng, dt, a, M, rows, w = c["engine"], c["dt"], c["a"], c["M"], c["rows"], c["w"]
    x, GU, D, dv, h = c["x"], c["GU"], c["D"], c["dv"], BN // 2
    E, p, d, ybar = len(GU), D[0].shape[0], x.shape[1], np.asarray(ybar, dt)
    g = {"x": np.zeros(x.shape, dt), "w": np.zeros(w.shape, dt), "GU": [None] * E, "D": [None] * E,
         "gu": np.zeros((E, 2 * M), dt), "dv": np.zeros((E, p), dt)}
    for r in np.flatnonzero(c["counts"]):
        t = c["order"][c["off"][r]:c["off"][r + 1]]
        I, wr, n, Xq = rows[t], w[t], len(t), _cast(x[rows[t]], eng)
        Z = c["saved"][r]
        if Z is None:                                          # bucket-subset checkpointing: re-run K1
            Z = _k1(Xq, GU[r], c["gu"][r], M, eng, a, False)[0]
        elif isinstance(Z, tuple) or Z.dtype == np.uint16:     # 16-bit states: decode, re-add binary32 offsets
            Z = dec_up(Z, np.asarray(c["gu"][r], dt), M, dt)
        c["saved"][r] = None                                   # state is consumed (overwritten by dZ)
        Yb0 = ybar[I]
        Ybq, WYq, Dq = _cast(Yb0, eng), _cast(wr[:, None] * Yb0, eng), _cast(D[r], eng)
        dD = np.zeros((p, M), dt)
        for i in range(0, n, BM):                               # K3: fused down-adjoint + recompute
            for j0 in range(0, M, h):
                j1 = min(j0 + h, M)
                zg, zu = Z[i:i + BM, j0:j1], Z[i:i + BM, M + j0:M + j1]
                f, df = _act(zg, a)
                Hq = _cast(f * zu, eng)
                acc = np.zeros(zg.shape, dt)
                for k in range(0, p, BK):
                    acc += Ybq[i:i + BM, k:k + BK] @ Dq[k:k + BK, j0:j1]
                    dD[k:k + BK, j0:j1] += WYq[i:i + BM, k:k + BK].T @ Hq
                g["w"][t[i:i + BM]] += np.sum(acc * (f * zu), axis=1)
                hb = wr[i:i + BM, None] * acc
                Z[i:i + BM, j0:j1], Z[i:i + BM, M + j0:M + j1] = hb * df * zu, hb * f   # in place: Z -> dZ
        g["w"][t] += Yb0 @ np.asarray(dv[r], dt)                # <ybar_i, d_r>
        g["D"][r] = dD
        g["gu"][r] = Z.sum(axis=0)                              # segment sums [g_bar; u_bar]
        g["dv"][r] = (wr[:, None] * Yb0).sum(axis=0)            # segment sum d_bar
        Zq = _cast(Z, eng)
        g["GU"][r] = _gemm(Zq.T, Xq, eng)                       # K4: [G_bar; U_bar] = dZ^T X_r
        np.add.at(g["x"], I, _gemm(Zq, _cast(GU[r], eng), eng))  # K5: X_bar_r = dZ [G; U], accumulating
    return g


def enc_up(Z, b, M, exact_g):
    """[ZG exact (gated) | rn(ZG - g)] and rn(ZU - o): o_j = u_j (C6 split) only if |ZU - u_j| <= |ZU| on EVERY row of
    column j, else o_j = 0 (no split): |rn(ZU - o) + o - ZU| <= (u' + 3u32)|ZU| entrywise; o kept as 1 bit per column."""
    z0 = ~np.all(np.abs(Z[:, M:] - b[M:]) <= np.abs(Z[:, M:]), axis=0)
    g = Z[:, :M].copy() if exact_g else enc16(Z[:, :M] - b[:M])
    return g, enc16(Z[:, M:] - np.where(z0, 0, b[M:]).astype(Z.dtype)), np.packbits(z0)


def dec_up(s, b, M, dt):
    if not isinstance(s, tuple):                                # bf187 (THM-C6): rn(Z - b) + b
        return dec16(s, dt) + b
    g = s[0] if s[0].dtype != np.uint16 else dec16(s[0], dt) + b[:M]
    return np.concatenate([g, dec16(s[1], dt) + np.where(np.unpackbits(s[2], count=M) > 0, 0, b[M:]).astype(dt)], 1)


def state_bytes(saved):
    return sum(v.nbytes for s in saved if s is not None for v in (s if isinstance(s, tuple) else (s,)))


def dense_grads(g, E, shapes):
    """Convenience: expand the None-padded per-expert lists into dense (E, ...) arrays."""
    return {k: np.stack([v if v is not None else np.zeros(shapes[k]) for v in g[k]]) for k in ("GU", "D")}
