"""I5: fused varlen gather / scatter. The unpad (gather) is folded into the row loads of the first token-wise projection
and the pad (scatter) into the epilogue of the last one, so a packed layer stack adds no separate memory pass (THM-I5).

Index arithmetic: with lengths L_b <= Tmax and cu = [0, L_0, L_0 + L_1, ...], packed row r of segment b (cu_b <= r < cu_{b+1})
is padded row (b, r - cu_b), i.e. flat row  idx[r] = b * Tmax + (r - cu_b)  of the padded tensor viewed as (B * Tmax, H).
idx is strictly increasing, injective, and hits exactly the valid rows (t < L_b): gather = pack, scatter = unpack.
Every GEMM here is the same row-tiled kernel (BM rows x BK reduction slices, binary32 accumulation in the (1,8,7) engine)
whether its rows come from a packed array or from the padded array through idx, so fused == separate bit for bit.
Backward: a gathered input's cotangent is scattered from the epilogue into zeros (padding rows get exactly 0); a scattered
output's cotangent is gathered on load; dW / db reduce over packed rows in tile order (same as the separate path).

STATUS: exact drop-in; the registry's "> 30 % of token-wise traffic" premise is refuted (kills/KILL-I5-fused-gather-traffic.md:
18-23 % of one layer's fwd+bwd activations, <= 8.6 % of a 4-layer stack); it removes 100 % of the separate pack/unpack passes.

    yp = gather_linear(xpad, L, W, b)              # (T_tot, H_out): first projection reading padded rows
    ypad = linear_scatter(xp, W, b, L, Tmax)       # (B, Tmax, H_out): last projection writing padded rows
"""
import numpy as np

from i1_wide_asymmetric_softmax import _require, rn
from i2_varlen_compaction import offsets, plan

BM, BK = 128, 128                # row tile and reduction slice of the token-wise GEMM (SRAM: see tile_bytes)
SRAM_LIMIT = 192 * 1024


def row_index(lengths, Tmax):
    """Flat padded row of every packed row (int64, strictly increasing)."""
    L = np.asarray(lengths, np.int64)
    _require(np.all(L >= 0) and np.all(L <= Tmax), "lengths must satisfy 0 <= L_b <= Tmax")
    cu = offsets(L)
    return np.repeat(np.arange(len(L), dtype=np.int64) * Tmax - cu[:-1], L) + np.arange(int(cu[-1]), dtype=np.int64)


def _mm(A, B, eng):
    return A @ B if eng == "fp64" else np.matmul(rn(A), rn(B), dtype=np.float32)


def _gemm_rows(load, n, W, b, eng):
    """Row-tiled Y = X W^T + b where load(r0, r1) returns rows [r0, r1) of X (a slice or an index gather)."""
    H_out, H_in = W.shape
    Y = np.zeros((n, H_out), np.float64 if eng == "fp64" else np.float32)
    for r0 in range(0, n, BM):
        Xt = load(r0, min(r0 + BM, n))
        acc = np.zeros((Xt.shape[0], H_out), Y.dtype)
        for k0 in range(0, H_in, BK):
            acc += _mm(Xt[:, k0:k0 + BK], W[:, k0:k0 + BK].T, eng)
        Y[r0:r0 + Xt.shape[0]] = acc + (0 if b is None else (b if eng == "fp64" else rn(b)))
    return Y


def _dW(G_load, X_load, n, H_out, H_in, eng):
    """dW = sum over row tiles of G_t^T X_t (tile order), db = sum of G rows (binary32 / binary64)."""
    dt = np.float64 if eng == "fp64" else np.float32
    dW, db = np.zeros((H_out, H_in), dt), np.zeros(H_out, dt)
    for r0 in range(0, n, BM):
        r1 = min(r0 + BM, n)
        G, X = G_load(r0, r1), X_load(r0, r1)
        dW += _mm(G.T, X, eng)
        db += G.sum(0, dtype=dt)
    return dW, db


def gather_linear(xpad, lengths, W, b=None, eng="fp64"):
    """First token-wise projection on a padded batch: rows are gathered on load. Returns (T_tot, H_out)."""
    B, Tmax, H_in = xpad.shape
    idx, flat = row_index(lengths, Tmax), xpad.reshape(B * Tmax, H_in)
    return _gemm_rows(lambda r0, r1: flat[idx[r0:r1]], idx.size, W, b, eng)


def gather_linear_bwd(dyp, xpad, lengths, W, eng="fp64"):
    """Cotangents of gather_linear: dxpad (padding rows exactly 0, valid rows scattered from the dX epilogue), dW, db."""
    B, Tmax, H_in = xpad.shape
    idx, flat = row_index(lengths, Tmax), xpad.reshape(B * Tmax, H_in)
    dx = np.zeros((B * Tmax, H_in), np.float64 if eng == "fp64" else np.float32)
    dx[idx] = _gemm_rows(lambda r0, r1: dyp[r0:r1], idx.size, W.T, None, eng)      # epilogue scatter (idx injective)
    dW, db = _dW(lambda r0, r1: dyp[r0:r1], lambda r0, r1: flat[idx[r0:r1]], idx.size, W.shape[0], H_in, eng)
    return dx.reshape(B, Tmax, H_in), dW, db


def linear_scatter(xp, W, b, lengths, Tmax, eng="fp64", out=None):
    """Last token-wise projection writing padded rows in its epilogue. Padding rows are 0, or left untouched if `out`
    (B, Tmax, H_out) is given. Returns (B, Tmax, H_out)."""
    B = len(lengths)
    idx = row_index(lengths, Tmax)
    _require(xp.shape[0] == idx.size, "packed rows do not match the lengths")
    yp = _gemm_rows(lambda r0, r1: xp[r0:r1], idx.size, W, b, eng)
    _require(out is None or out.flags.c_contiguous, "out must be C-contiguous (a reshaped copy would not be written back)")
    o = np.zeros((B * Tmax, W.shape[0]), yp.dtype) if out is None else out.reshape(B * Tmax, W.shape[0])
    o[idx] = yp                                                                     # epilogue scatter
    return o.reshape(B, Tmax, W.shape[0])


def linear_scatter_bwd(dypad, xp, W, lengths, eng="fp64"):
    """Cotangents of linear_scatter: the padded dY is gathered on load (padding rows never read): dxp, dW, db."""
    B, Tmax, H_out = dypad.shape
    idx, flat = row_index(lengths, Tmax), dypad.reshape(B * Tmax, H_out)
    dxp = _gemm_rows(lambda r0, r1: flat[idx[r0:r1]], idx.size, W.T, None, eng)
    dW, db = _dW(lambda r0, r1: flat[idx[r0:r1]], lambda r0, r1: xp[r0:r1], idx.size, H_out, W.shape[1], eng)
    return dxp, dW, db


def separate_linear(xp, W, b=None, eng="fp64"):
    """Reference token-wise projection on an already packed array (the separate-pass path uses this GEMM)."""
    return _gemm_rows(lambda r0, r1: xp[r0:r1], xp.shape[0], W, b, eng)


def tile_bytes(H_in, H_out_tile=128, op=2, acc=4):
    """Per-program SRAM of the row-tiled GEMM with gathered rows: X tile (BM x BK), W tile (H_out_tile x BK), binary32
    accumulator (BM x H_out_tile), the tile's BM int64 row indices (the only addition of the fused load)."""
    return BM * BK * op + H_out_tile * BK * op + BM * H_out_tile * acc + BM * 8


def cost(lengths, Tmax, H=4096, F=None, layers=1, bytes_act=2, gated=True):
    """HBM bytes per layer stack, forward + backward, of the separate pack/unpack passes vs the fused loads/epilogues,
    against the token-wise layers' own traffic (QKV H->3H, out H->H, MLP up H->F (x2 if gated), down F->H per layer:
    activations in + out, weights once). Removed: pack write + re-read and unpack read + write of the packed tensor."""
    L = np.asarray(lengths, np.int64)
    B, T = len(L), int(L.sum())
    F = F or 4 * H
    up = 2 * F if gated else F
    act = T * (H + 3 * H + H + H + H + up + F + H) * bytes_act                         # per layer, forward
    wts = (3 * H * H + H * H + H * up + F * H) * bytes_act
    tokenwise = layers * (3 * act + 3 * wts)                                         # fwd + bwd (dX and dW GEMMs)
    removed = 2 * (4 * T * H * bytes_act) if plan(L, Tmax) == "packed" else 0        # fwd + bwd: 4 T H per direction
    first_last = 3 * (T * (H + 3 * H) + T * (F + H)) * bytes_act + 3 * (3 * H * H + F * H) * bytes_act
    return dict(B=B, Tmax=Tmax, T_tot=T, plan=plan(L, Tmax), removed_bytes=removed, tokenwise_bytes=tokenwise,
                frac_of_stack=removed / (tokenwise + removed), frac_of_first_last=removed / (first_last + removed),
                sram=tile_bytes(H))
