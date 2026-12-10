"""A3: causal depthwise short convolution (K taps) with SiLU, segment masks and an initial window: forward + exact adjoint.

    v_t = cb + sum_{k<K} [seg_t == seg_{t-k}] w_k * x_{t-k},   y_t = silu(v_t),   x_{1-K..0} = X0 (K-1 rows, ids seg0).
Fused scheme: nothing but the layer input is kept for the backward (v is recomputed: K extra MACs per element).
Boundary factorisation (THM-A3 Thm 2): splitting the sequence at any P, the suffix needs only the last K-1 rows of
(X0, x[:P]) with their segment ids, and returns exactly K-1 cotangent rows to the prefix (X0bar).
Reduction of wbar over long T: per-tile binary32 partial sums of <= WBAR_BLOCK rows, combined in a fixed order.
"""
import numpy as np

WBAR_BLOCK = 256


def silu(v):
    return v / (1 + np.exp(-v))


def dsilu(v):
    s = 1 / (1 + np.exp(-v))
    return s * (1 + v * (1 - s))


def conv_fwd(w, cb, x, X0, seg, seg0):
    """v_t = cb + sum_k [seg_t == seg_{t-k}] w_k * x_{t-k}, x_{1-K..0} = X0 (rows), returns (silu(v), v)."""
    K, T = w.shape[0], x.shape[0]
    xe, se = np.concatenate([X0, x]), np.concatenate([seg0, seg])
    if not np.all(np.diff(se) >= 0):
        raise ValueError("segment ids (window then sequence) must be non-decreasing: reused ids would leak")
    v = np.broadcast_to(cb, x.shape).astype(np.result_type(x, w)).copy()
    for k in range(K):
        idx = np.arange(T) + K - 1 - k
        v = v + np.where((se[idx] == seg)[:, None], w[k] * xe[idx], 0)
    return silu(v), v


def conv_bwd(w, x, X0, seg, seg0, v, ybar, cb=None):
    """Returns (xbar, X0bar, wbar, cbbar) of conv_fwd for output cotangent ybar. v=None: fused mode, v is recomputed
    with conv_fwd's own routine (bitwise identical to the forward); otherwise the stored v is used."""
    K, T = w.shape[0], x.shape[0]
    if v is None:
        if cb is None:
            raise ValueError("fused mode (v=None) needs the conv bias cb to recompute v")
        v = conv_fwd(w, cb, x, X0, seg, seg0)[1]
    xe, se = np.concatenate([X0, x]), np.concatenate([seg0, seg])
    vbar = ybar * dsilu(v)
    xebar, wbar = np.zeros_like(xe, dtype=vbar.dtype), np.zeros_like(w, dtype=vbar.dtype)
    for k in range(K):
        idx = np.arange(T) + K - 1 - k
        msk = (se[idx] == seg)[:, None]
        c = np.where(msk, vbar, 0)
        wbar[k] = _blocked_sum(np.where(msk, vbar * xe[idx], 0))   # select: masked rows may hold Inf/NaN
        xebar[idx] += c * w[k]
    return xebar[K - 1:], xebar[:K - 1], wbar, _blocked_sum(vbar)


def _blocked_sum(a, b=WBAR_BLOCK):
    """Column sums of a (T, D): binary32-style partial sums over row blocks of b, then over the ceil(T/b) partials
    (error gamma_{b-1} + gamma_{ceil(T/b)-1} instead of gamma_{T-1} for a sequential reduction)."""
    T = a.shape[0]
    nb = -(-T // b)
    pad = np.concatenate([a, np.zeros((nb * b - T,) + a.shape[1:], a.dtype)])
    return pad.reshape(nb, b, *a.shape[1:]).sum(1).sum(0)


def boundary_window(x, seg, X0, seg0):
    """Boundary state after x: last K-1 rows of (X0, x) and their segment ids."""
    K1 = X0.shape[0]
    xe, se = np.concatenate([X0, x]), np.concatenate([seg0, seg])
    return xe[len(xe) - K1:], se[len(se) - K1:]
