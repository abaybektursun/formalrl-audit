"""A4(a): complex-diagonal (damped-oscillatory) chunk scan through the real A8 scan (THM-A4 §2).

Real form of a complex diagonal state (pairs (2j, 2j+1) of the N state dims = one complex state each, per head):
    H_t = gamma_t R(theta_t) H_{t-1} + B_t (Delta_t x_t)^T,   y_t = H_t^T C_t + D x_t,
gamma_t = exp(-exp(A_log) Delta_t) (A8's real decay, 0 across a segment reset), R(theta) = block-diag of 2 x 2 rotations
by theta_{t,j} (per group g and pair j: theta has shape (T, G, N / 2)), i.e. h_t = e^{a_t + i theta_t} h_{t-1} + b_t Delta_t x_t
with a_t = -exp(A_log) Delta_t <= 0. With the cumulative angle Phi_t = sum_{s <= t, same segment} theta_s and the rotated
frame Ht_t = R(-Phi_t) H_t (exact: rotations commute on each pair),
    Ht_t = gamma_t Ht_{t-1} + Bt_t (Delta_t x_t)^T,   y_t = Ht_t^T Ct_t + D x_t,   Bt = R(-Phi) B,  Ct = R(-Phi) C,
which is exactly impl/a8's real scan on (Bt, Ct) (the "RoPE trick"). Phi restarts at every segment start (a reset frees
the frame), is accumulated in binary64 and reduced mod 2 pi before cos / sin; Bt, Ct are then GEMM operands (rounded to
(1,8,7) in the low-mantissa engines: one rounding more than a representable B, C). Adjoint: A8's adjoint gives the
cotangents of (Bt, Ct); B-bar = R(Phi) Bt-bar, C-bar = R(Phi) Ct-bar, and with J(u, w) = (w, -u) on each pair,
Phi-bar_t = <Bt-bar_t, J Bt_t> + <Ct-bar_t, J Ct_t> (pairwise), theta-bar = reverse cumsum of Phi-bar within each segment.
The initial state is in the original frame (Phi_{-1} = 0); the final state is rotated back by R(Phi_T).

    y, hT, ctx = scan_forward(x, dt, A_log, B, C, theta, seg, dt_bias, D, h0, eng="bf16x1");  g = scan_backward(ybar, ctx)
"""
import numpy as np

from a8_tiled_semisep_scan import CHUNK, rn, ssd_backward, ssd_forward


def angles(theta, seg, block=64):
    """Cumulative angle per segment, Phi_t = sum_{s in seg(t), s <= t} theta_s, accumulated in binary64 in blocks of 64
    tokens with the running angle reduced mod 2 pi between blocks (a single long cumsum loses ~ sqrt(T) u |Phi| rad:
    5e-11 in y at T = 32768, |theta| ~ 3; hunt-w5). Complex theta (complex-step checks) is accumulated without reduction."""
    th = np.asarray(theta) if np.iscomplexobj(theta) else np.asarray(theta, np.float64)
    Phi = np.empty_like(th)
    bounds = np.concatenate([[0], np.flatnonzero(seg[1:] != seg[:-1]) + 1, [len(seg)]])
    for a, e in zip(bounds[:-1], bounds[1:]):
        carry = np.zeros_like(th[0])
        for b0 in range(a, e, block):
            b1 = min(b0 + block, e)
            blk = carry + np.cumsum(th[b0:b1], 0)
            Phi[b0:b1] = blk if np.iscomplexobj(blk) else np.mod(blk, 2 * np.pi)
            carry = Phi[b1 - 1]
    return Phi


def rotate(M, Phi, sign=-1):
    """R(sign * Phi) applied on state pairs of M (..., N): (u, w) -> (u c - s w s', ...) with c = cos Phi, s = sin Phi."""
    c, s = np.cos(Phi), sign * np.sin(Phi)
    u, w = M[..., 0::2], M[..., 1::2]
    out = np.empty(np.broadcast_shapes(M.shape), dtype=np.result_type(M, c))
    out[..., 0::2], out[..., 1::2] = u * c - w * s, u * s + w * c
    return out


def _J(M):
    """J on pairs: (u, w) -> (w, -u)  (d/dPhi of R(-Phi) M = J R(-Phi) M)."""
    out = np.empty_like(M)
    out[..., 0::2], out[..., 1::2] = M[..., 1::2], -M[..., 0::2]
    return out


def scan_forward(x, dt, A_log, B, C, theta, seg=None, dt_bias=None, D=None, h0=None, dt_min=0.0, dt_max=np.inf,
                 eng="fp64", chunk=CHUNK, bounds=None):
    """Complex-diagonal scan. B, C (T, G, N) with N even; theta (T, G, N / 2). Returns y, final state (H, N, P), ctx."""
    T, G, N = B.shape
    if N % 2 or np.shape(theta) != (T, G, N // 2):
        raise ValueError("state dim N must be even and theta must have shape (T, G, N / 2)")
    seg = np.zeros(T, np.int64) if seg is None else np.asarray(seg, np.int64)
    Phi = angles(theta, seg)
    Bt, Ct = rotate(np.asarray(B), Phi), rotate(np.asarray(C), Phi)
    y, hT, ctx = ssd_forward(x, dt, A_log, Bt, Ct, seg, dt_bias, D, h0, dt_min, dt_max, eng=eng, chunk=chunk,
                             bounds=bounds)
    H = x.shape[1]
    PhiT = np.repeat(Phi[-1], H // G, axis=0)                                    # (H, N / 2): last token's frame
    hT_orig = np.swapaxes(rotate(np.swapaxes(hT, 1, 2), PhiT[:, None, :], sign=+1), 1, 2)
    ctx.update(Phi=Phi, Bt=Bt, Ct=Ct, seg_c=seg, hT_orig=hT_orig, G_c=G)
    return y, hT_orig, ctx


def scan_backward(ybar, ctx, hfin_bar=None):
    """Cotangents x, dt, dt_bias, A_log, D, h0 (from impl/a8), B, C, theta."""
    Phi, Bt, Ct, seg, G = ctx["Phi"], ctx["Bt"], ctx["Ct"], ctx["seg_c"], ctx["G_c"]
    H = ybar.shape[1]
    hb_rot, PhiT = None, np.repeat(Phi[-1], H // G, axis=0)
    if hfin_bar is not None:                                                     # hT = R(Phi_T) Ht_T
        hb_rot = np.swapaxes(rotate(np.swapaxes(hfin_bar, 1, 2), PhiT[:, None, :], sign=-1), 1, 2)
    g = ssd_backward(ybar, ctx, hb_rot)
    Btb, Ctb = np.asarray(g.pop("B"), np.result_type(g["dt"], Bt)), np.asarray(g.pop("C"), np.result_type(g["dt"], Ct))
    if ctx["eng"] != "fp64":                         # pair the cotangents with the operands the engine used (alg-w5:
        Bt, Ct = rn(Bt).astype(np.float64), rn(Ct).astype(np.float64)   # theta-bar error 3.8e-2 -> ~4e-3)
    dPhi = (Btb * _J(Bt))[..., 0::2] + (Btb * _J(Bt))[..., 1::2] + (Ctb * _J(Ct))[..., 0::2] + (Ctb * _J(Ct))[..., 1::2]
    if hfin_bar is not None:                                                     # d hT / d Phi_T on each pair
        v = np.swapaxes(ctx["hT_orig"], 1, 2)                                    # (H, P, N)
        hb = np.swapaxes(hfin_bar, 1, 2)
        per_head = (hb[..., 1::2] * v[..., 0::2] - hb[..., 0::2] * v[..., 1::2]).sum(1)   # (H, N / 2)
        dPhi = dPhi.copy()
        dPhi[-1] += per_head.reshape(G, H // G, -1).sum(1)
    bnds = np.concatenate([[0], np.flatnonzero(seg[1:] != seg[:-1]) + 1, [len(seg)]])
    theta_bar = np.empty_like(dPhi)                                             # reverse cumsum within each segment (a
    for a, e in zip(bnds[:-1], bnds[1:]):                                       # true restart, so NaN cannot cross)
        theta_bar[a:e] = np.flip(np.cumsum(np.flip(dPhi[a:e], 0), 0), 0)
    g.update(B=rotate(Btb, Phi, sign=+1), C=rotate(Ctb, Phi, sign=+1), theta=theta_bar)
    return g
