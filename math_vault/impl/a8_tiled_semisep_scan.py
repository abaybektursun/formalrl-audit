"""A8: tile-scheduled 1-semiseparable chunk scan (Mamba-2/SSD type) with segment resets: forward + exact adjoint.
Delta_t = clip(softplus(dt_t + dt_bias), dt_min, dt_max), a_t = -exp(A_log) Delta_t, H_t = gamma_t H_{t-1} + B_t (Delta_t x_t)^T,
y_t = H_t^T C_t + D x_t, gamma_t = exp(a_t) in a segment, 0 where seg[t] != seg[t-1].  Shapes: x (T,H,P), dt (T,H), A_log (H,),
B, C (T,G,N), seg (T,), h0 (H,N,P); head h uses group h // (H // G).  Engines: 'fp64'; 'bf16x1' ((1,8,7) operands, binary32
accumulation); 'bf16x2' (binary32 GEMM operands split into two (1,8,7) slices after a power-of-two row prescale, THM-A1).
Kernels (THM-A8 §3): K1 chunk_state, K2 state_passing, K3 chunk_scan, K4/K5 costates, K6 chunk backward; only boundary
states are kept (retain_states=False: none).  Chunks: uniform (default) or any contiguous list (bounds=, THM-A11);
x, B, C may come from a provider(s, e) and their cotangents go to a consumer (fused conv, THM-A9).
"""
import numpy as np

CHUNK, BN_FWD, BN_BWD, BK, SRAM_LIMIT = 128, 32, 16, 32, 192 * 1024
PRESCALE_EXP = 40          # row max -> 2^40 before 2-slicing (headroom 2^88 for |B| * k before binary32 overflow)
f32 = np.float32
_sel = lambda w, v: np.where(w != 0, w * v, 0)   # decay x state as a SELECT: 0 x NaN state -> 0 (THM-A11)
_rows = lambda c, seg, j0, j1: slice(j0, int(np.searchsorted(seg, seg[min(j1, seg.size) - 1], "right"))) \
    if c["restart"] else slice(0, seg.size)       # explicit bounds: rows meeting tile J (block-diagonal + causal skip)


def rn(x):
    """Round to (1,8,7) (bfloat16, RNE), returned as binary32."""
    b = np.asarray(x, f32).view(np.uint32)
    return ((b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(f32)


def mm(A, B, eng, split=None):
    """A @ B (batched). split='A'|'B': that operand is a binary32 intermediate -> 2 slices under 'bf16x2'."""
    if eng == "fp64":
        return A @ B
    if split is None or eng == "bf16x1":
        return np.matmul(rn(A), rn(B), dtype=f32)
    if split == "B":
        return np.swapaxes(mm(np.swapaxes(B, -1, -2), np.swapaxes(A, -1, -2), eng, "A"), -1, -2)
    mx = np.max(np.abs(A), axis=-1, keepdims=True)
    e = (np.where(mx > 0, np.frexp(np.where(mx > 0, mx, 1))[1], 0) - PRESCALE_EXP).astype(np.int32)
    As = np.ldexp(A, -e).astype(f32)                      # rows scaled to max ~2^40: low slices of entries >= 2^-158 max stay normal
    h = rn(As)
    l = rn(As - h)
    Bq = rn(B)
    return np.ldexp(np.matmul(h, Bq, dtype=f32) + np.matmul(l, Bq, dtype=f32), e).astype(f32)


def _ds_cumsum(a, eng):
    """Prefix sums along the last axis as hi + lo (double-single in binary32: error ~ u |S| instead of gamma_C sum|a|)."""
    if eng == "fp64":
        return np.cumsum(a, -1), np.zeros_like(a)
    hi = np.add.accumulate(a, axis=-1, dtype=f32)
    prev = np.concatenate([np.zeros_like(hi[..., :1]), hi[..., :-1]], -1)
    bb = (hi - prev).astype(f32)
    err = ((prev - (hi - bb)) + (a - bb)).astype(f32)    # two-sum: exact rounding error of each step
    return hi, np.add.accumulate(err, axis=-1, dtype=f32)


def _chunk_decay(a, seg, seg_prev, eng, restart=False):
    """Per-chunk decay data from a (G,Hg,C) and seg (C,): L (G,Hg,C,C), d (into-chunk), le (to-chunk-end), delta.
    restart (explicit bounds): prefix sums restart at every segment start inside the chunk (grouped programs, THM-A12)."""
    parts = [_ds_cumsum(v, eng) for v in np.split(a, np.flatnonzero(np.diff(seg)) + 1 if restart else [], axis=-1)]
    hi, lo = np.concatenate([v[0] for v in parts], -1), np.concatenate([v[1] for v in parts], -1)
    C = seg.size
    tri = np.tril(np.ones((C, C), bool)) & (seg[:, None] == seg[None, :])
    D = (hi[..., :, None] - hi[..., None, :]) + (lo[..., :, None] - lo[..., None, :])
    L = np.where(tri, np.exp(np.where(tri, D, 0)), 0)
    md, ml = seg == seg_prev, seg == seg[-1]
    d = np.where(md, np.exp(np.where(md, hi + lo, 0)), 0)
    le = np.where(ml, np.exp(np.where(ml, (hi[..., -1:] - hi) + (lo[..., -1:] - lo), 0)), 0)
    return L.astype(a.dtype), d.astype(a.dtype), le.astype(a.dtype), d[..., -1].astype(a.dtype)


def _prep(x, dt, A_log, B, C, seg, dt_bias, dt_min, dt_max, eng, chunk, bounds=None, h0_none=False):
    """bounds=None: uniform chunks over the zero-padded sequence; else contiguous (s, e) chunks covering [0, T)."""
    T, H = dt.shape
    G, N = (B.shape[1:] if B is not None else (None, None))
    dtype, explicit = (np.float64 if eng == "fp64" else f32), bounds is not None
    if bounds is None:
        Q = -(-T // chunk)
        pad = Q * chunk - T
        bounds = [(q * chunk, (q + 1) * chunk) for q in range(Q)]
    else:
        pad = 0
        if not (bounds[0][0] == 0 and bounds[-1][1] == T and all(b[1] == n[0] < n[1] for b, n in zip(bounds, bounds[1:]))):
            raise ValueError("bounds must be contiguous non-empty chunks covering [0, T)")
    seg = np.zeros(T, np.int64) if seg is None else np.asarray(seg, np.int64)
    if eng not in ("fp64", "bf16x1", "bf16x2"):
        raise ValueError(f"unknown engine {eng!r}")
    if not np.all(np.diff(seg) >= 0):
        raise ValueError("segment ids must be non-decreasing (contiguous runs): reused ids would leak")
    u = dt + (0 if dt_bias is None else dt_bias)
    sp = np.logaddexp(0, u)
    Delta = np.clip(sp, dt_min, dt_max)
    act = (sp > dt_min) & (sp < dt_max)
    reset = np.concatenate([[h0_none], seg[1:] != seg[:-1]])   # no initial state: position 0 is a reset (exact)
    A = -np.exp(A_log)
    a = np.where(reset[:, None], 0, Delta * A)
    padf = lambda v: None if v is None else np.concatenate([v, np.zeros((pad,) + v.shape[1:], v.dtype)]).astype(dtype)
    return dict(T=T, H=H, P=None if x is None else x.shape[2], G=G, N=N, Q=len(bounds), dtype=dtype, eng=eng,
                restart=explicit, chunk=chunk, bounds=bounds, Tp=T + pad, A=A, Delta=Delta, act=act, u=u, reset=reset,
                x=x, a=padf(a), X=padf(x), Dl=padf(Delta), B=padf(B), C=padf(C), seg=np.concatenate([seg, np.full(pad, seg[-1])]))


def _chunk(c, q):
    """Chunk q: a, Delta (G,Hg,C), raw x (G,Hg,C,P), B, C (G,C,N), seg, seg_prev. Delta is never folded into x (x stays
    (1,8,7)-representable); it scales the binary32 left operands. x, B, C come from c['provider'] if set."""
    (s, e), G = c["bounds"][q], c["G"]
    if c.get("provider") is not None:                        # rows past T (uniform padding) act as zeros
        z = lambda v: np.concatenate([v, np.zeros((e - s - len(v),) + v.shape[1:])]).astype(c["dtype"])
        xq, Bq, Cq = (z(np.asarray(v)) for v in c["provider"](s, min(e, c["T"])))
    else:
        xq, Bq, Cq = c["X"][s:e], c["B"][s:e], c["C"][s:e]
    Hg = c["H"] // G
    a, Dl = c["a"][s:e].T.reshape(G, Hg, -1), c["Dl"][s:e].T.reshape(G, Hg, -1)
    X = xq.transpose(1, 0, 2).reshape(G, Hg, e - s, xq.shape[2])
    sp = c["seg"][s - 1] if s > 0 else c["seg"][0]
    return a, Dl, X, Bq.transpose(1, 0, 2), Cq.transpose(1, 0, 2), c["seg"][s:e], sp


def _states(c, h0):
    """K1 (chunk_state) + K2 (state_passing): boundary states Hb[q] = carry-in state of chunk q, shape (Q,G,Hg,N,P)."""
    eng, G, Hg, N, P = c["eng"], c["G"], c["H"] // c["G"], c["N"], c["P"]
    Hb = {}                                       # carry-ins of continuation chunks only (a segment opener reads none)
    Hcur = np.zeros((G, Hg, N, P), c["dtype"]) if h0 is None else h0.reshape(G, Hg, N, P).astype(c["dtype"])
    for q in range(c["Q"]):
        a, Dl, X, Bc, Cc, seg, sp = _chunk(c, q)
        _, _, le, delta = _chunk_decay(a, seg, sp, eng, c["restart"])
        Hb.update({} if c["reset"][c["bounds"][q][0]] else {q: Hcur})
        local = mm(np.swapaxes((le * Dl)[..., None] * Bc[:, None], -1, -2), X, eng, "A")  # B^T diag(le Delta) x
        Hcur = (_sel(delta[..., None, None], Hcur) + local).astype(c["dtype"])
    return Hb, Hcur


def ssd_forward(x, dt, A_log, B, C, seg=None, dt_bias=None, D=None, h0=None, dt_min=0.0, dt_max=np.inf,
                eng="fp64", chunk=CHUNK, retain_states=True, bounds=None, provider=None, dims=None):
    """Returns y (T,H,P), final state (H,N,P), ctx. provider(s, e) -> (x, B, C) rows of chunk [s, e) replaces stored
    x, B, C (pass x = B = C = None, dims = (P, G, N)); it is called again in the backward and nothing is kept."""
    c = _prep(x, dt, A_log, B, C, seg, dt_bias, dt_min, dt_max, eng, chunk, bounds, h0 is None)
    if provider is not None:
        c.update(provider=provider, P=dims[0], G=dims[1], N=dims[2])
    Hb, Hfin = _states(c, h0)
    Y = np.zeros((c["Tp"], c["H"], c["P"]), c["dtype"])
    for q in range(c["Q"]):                                                          # K3 chunk_scan, grid (q, g)
        a, Dl, X, Bc, Cc, seg, sp = _chunk(c, q)
        (s, e) = c["bounds"][q]
        L, d, _, _ = _chunk_decay(a, seg, sp, eng, c["restart"])
        Gm = mm(Cc, np.swapaxes(Bc, -1, -2), eng)                                    # C B^T per group (inputs)
        Yq = _sel(d[..., None], mm(Cc[:, None], Hb.get(q, np.zeros_like(Hfin)), eng, "B"))         # carry-in term
        for j0 in range(0, e - s, BN_FWD):
            J, R = slice(j0, j0 + BN_FWD), _rows(c, seg, j0, j0 + BN_FWD)
            Yq[..., R, :] = Yq[..., R, :] + mm(L[..., R, J] * Gm[:, None, R, J] * Dl[..., None, J], X[..., J, :], eng, "A")
        Yq = Yq.reshape(c["H"], e - s, c["P"]).transpose(1, 0, 2)
        if D is not None:                                                            # skip term in the same epilogue
            ev = min(e, c["T"])
            xs = c["x"][s:ev] if c["x"] is not None else X.reshape(c["H"], e - s, c["P"]).transpose(1, 0, 2)[:ev - s]
            Yq = Yq[:ev - s] + D[:, None] * xs
            e = ev
        Y[s:e] = Yq
    c.update(Hb=Hb if retain_states else None, h0=h0, D=D)
    return Y[:c["T"]].astype(c["dtype"]), Hfin.reshape(c["H"], c["N"], c["P"]), c


def ssd_backward(ybar, c, hfin_bar=None, consumer=None):
    """Exact adjoint of ssd_forward: returns dict x, dt, dt_bias, A_log, B, C, D, h0. consumer(s, e, xbar, Bbar, Cbar)
    receives the per-chunk cotangents of the provider's x, B, C instead (they are then omitted from the result)."""
    eng, G, N, P, Q = c["eng"], c["G"], c["N"], c["P"], c["Q"]
    Hg, dtp, T = c["H"] // G, c["dtype"], c["T"]
    Hb = c["Hb"] if c["Hb"] is not None else _states(c, c["h0"])[0]
    Yb = np.concatenate([ybar, np.zeros((c["Tp"] - T,) + ybar.shape[1:])]).astype(dtp)
    Ybq = lambda q: Yb[c["bounds"][q][0]:c["bounds"][q][1]].transpose(1, 0, 2).reshape(G, Hg, -1, P)
    # K4: chunk-local costate term U_q = C^T diag(d) Ybar;  K5: costate passing  Lin[q-1] = U_q + delta_q Lin[q]
    U, dl = [], []
    for q in range(Q):
        a, Dl, X, Bc, Cc, seg, sp = _chunk(c, q)
        _, d, _, delta = _chunk_decay(a, seg, sp, eng, c["restart"])
        nr = int(np.sum(seg == sp)) if q > 0 or c["h0"] is not None else 0   # rows with d != 0: the carried-in prefix
        U.append(mm(np.swapaxes(Cc[:, :nr], -1, -2)[:, None], d[..., :nr, None] * Ybq(q)[..., :nr, :], eng, "B") if nr
                 else np.zeros((G, Hg, N, P), dtp))
        dl.append(delta)
    Lin = np.zeros((Q, G, Hg, N, P), dtp)
    Lcur = np.zeros((G, Hg, N, P), dtp) if hfin_bar is None else hfin_bar.reshape(G, Hg, N, P).astype(dtp)
    for q in range(Q - 1, -1, -1):
        Lin[q] = Lcur
        Lcur = (U[q] + _sel(dl[q][..., None, None], Lcur)).astype(dtp)
    keep = consumer is None
    gx, gB, gC = (np.zeros((T, c["H"], P)), np.zeros((c["Tp"], G, N), dtp), np.zeros((c["Tp"], G, N), dtp)) if keep \
        else (None, None, None)
    ga, gxx, gD = np.zeros_like(c["a"]), np.zeros((c["Tp"], c["H"])), 0.0
    for q in range(Q):                                                              # K6, grid (q, g), tiles J
        a, Dl, X, Bc, Cc, seg, sp = _chunk(c, q)
        (s, e), ch = c["bounds"][q], c["bounds"][q][1] - c["bounds"][q][0]
        L, d, le, delta = _chunk_decay(a, seg, sp, eng, c["restart"])
        Yq, Hin, Lq = Ybq(q), Hb.get(q, np.zeros((G, Hg, N, P), dtp)), Lin[q]
        YH = mm(Yq, np.swapaxes(Hin, -1, -2), eng, "B")                              # Ybar Hin^T   (G,Hg,C,N)
        XL = Dl[..., None] * mm(X, np.swapaxes(Lq, -1, -2), eng, "B")                # X~ Lin^T     (G,Hg,C,N)
        BL = mm(Bc[:, None], Lq, eng, "B")                                           # B Lin        (G,Hg,C,P)
        gXq = le[..., None] * BL
        gCq = _sel(d[..., None], YH).sum(1)
        gBq = (le[..., None] * XL).sum(1)
        wH = _sel(d, np.sum(Cc[:, None] * YH, -1))
        wL = _sel(le, np.sum(Bc[:, None] * XL, -1))
        wLx = np.concatenate([np.zeros_like(wL[..., :1]), np.cumsum(wL[..., :-1], -1)], -1)     # sum_{j<r} wL_j
        ab = np.flip(np.cumsum(np.flip(wH, -1), -1), -1) + wLx + _sel(delta[..., None], np.sum(Lq * Hin, (-1, -2))[..., None])
        rows = np.arange(ch)
        for j0 in range(0, ch, BN_BWD):
            J, R = slice(j0, j0 + BN_BWD), _rows(c, seg, j0, j0 + BN_BWD)
            GJ = mm(Cc[:, R], np.swapaxes(Bc[:, J], -1, -2), eng)[:, None]            # (G,1,|R|,BN) inputs only
            ZJ = mm(Yq[..., R, :], np.swapaxes(X[..., J, :], -1, -2), eng) * Dl[..., None, J]   # Ybar X~_J^T
            MJ, NJ = L[..., R, J] * GJ, L[..., R, J] * ZJ
            gXq[..., J, :] += mm(np.swapaxes(MJ, -1, -2), Yq[..., R, :], eng, "A")
            gBq[:, J] += mm(np.swapaxes(NJ, -1, -2), Cc[:, None, R], eng, "A").sum(1)
            gCq[:, R] += mm(NJ, Bc[:, None, J], eng, "A").sum(1)
            V = np.flip(np.cumsum(np.flip(MJ * ZJ, -2), -2), -2)                      # V_rj = sum_{i>=r} W_ij
            ab[..., R] += np.sum(np.where(rows[R, None] > rows[None, J], V, 0), -1)
        ev = min(e, T)                                                                # valid (unpadded) rows
        gXt = gXq.reshape(c["H"], ch, P).transpose(1, 0, 2)[:ev - s]                  # cotangent of x~ = Delta x
        xs = c["x"][s:ev] if c["x"] is not None else X.reshape(c["H"], ch, P).transpose(1, 0, 2)[:ev - s]
        gxx[s:ev] = np.sum(gXt * xs, -1)                                              # its Delta part
        xbar = c["Delta"][s:ev][..., None] * gXt
        if c["D"] is not None:
            xbar = xbar + c["D"][:, None] * ybar[s:ev]
            gD = gD + np.sum(ybar[s:ev] * xs, (0, 2))
        if keep:
            gx[s:ev], gB[s:ev], gC[s:ev] = xbar, gBq.transpose(1, 0, 2)[:ev - s], gCq.transpose(1, 0, 2)[:ev - s]
        else:
            consumer(s, ev, xbar, gBq.transpose(1, 0, 2)[:ev - s], gCq.transpose(1, 0, 2)[:ev - s])
        ga[s:e] = ab.reshape(c["H"], ch).T
    ga = np.where(c["reset"][:, None], 0, ga[:T])
    gDelta = gxx[:T] + c["A"] * ga
    gdt = gDelta * (1 / (1 + np.exp(-c["u"]))) * c["act"]
    out = dict(dt=gdt, dt_bias=gdt.sum(0), A_log=np.sum(ga * c["Delta"], 0) * c["A"], h0=Lcur.reshape(c["H"], N, P))
    if keep:
        out.update(x=gx[:T], B=gB[:T], C=gC[:T])
    if c["D"] is not None:                    # stored x: one global reduction (as before); provider: per-chunk sums
        out["D"] = np.sum(ybar * c["x"], (0, 2)) if c["x"] is not None else gD
    return out


from a8_plan import plan, sram_plan  # noqa: E402,F401  (planner: impl/a8_plan.py, THM-A8 §3-4)
