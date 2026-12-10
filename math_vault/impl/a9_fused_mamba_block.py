"""A9: fused Mamba block = depthwise causal conv (K taps, SiLU) recomputed inside the chunk-scan programs.

Unfused: u = SiLU(conv(xBC)) (T x (HP + 2GN)) is materialised between the conv and the scan and kept for the backward.
Fused (THM-A9): the scan (impl/a8) asks a provider for each chunk's x, B, C; the provider reads the chunk's xBC rows plus
the K-1 halo rows before it (previous chunk or the initial window X0, with their segment ids) and recomputes u in the
program; the backward hands each chunk's cotangents of x, B, C to a consumer that runs the conv adjoint on the same rows
and adds the K-1 halo cotangent rows to the previous chunk (or X0); on a parallel grid those rows go to a (Q, K-1, Dc)
side buffer added by a deterministic epilogue (no cross-program race). Kept between forward and backward: xBC (the
block input, kept anyway), the boundary states (or nothing with retain_states=False) — never u.
Forward per-token outputs equal the unfused composition bit for bit (THM-A3 Thm 2) when the unfused path hands the scan u
in the engine dtype; the backward xBC cotangent differs at rounding level on the K-1 rows before each chunk start.
"""
import numpy as np

from a3_short_conv import conv_bwd, conv_fwd
from a8_tiled_semisep_scan import CHUNK, ssd_backward, ssd_forward


def _windows(xbc, seg, X0, seg0):
    """Extended input rows and ids: row t of the sequence is row t + K - 1; rows 0..K-2 are the initial window."""
    return np.concatenate([X0, xbc]), np.concatenate([seg0, seg])


def _split(u, H, P, G, N):
    n = u.shape[0]
    return (u[:, :H * P].reshape(n, H, P), u[:, H * P:H * P + G * N].reshape(n, G, N),
            u[:, H * P + G * N:].reshape(n, G, N))


def block_forward(xbc, dt, A_log, w, cb, dims, seg=None, dt_bias=None, D=None, h0=None, X0=None, seg0=None,
                  dt_min=0.0, dt_max=np.inf, eng="fp64", chunk=CHUNK, bounds=None, retain_states=True):
    """xbc (T, H*P + 2*G*N), dims = (H, P, G, N), conv weight w (K, Dc), bias cb (Dc,). Returns y, final state, ctx."""
    H, P, G, N = dims
    T, K = xbc.shape[0], w.shape[0]
    seg = np.zeros(T, np.int64) if seg is None else np.asarray(seg, np.int64)
    X0 = np.zeros((K - 1, xbc.shape[1]), xbc.dtype) if X0 is None else X0
    seg0 = np.full(K - 1, seg[0] if T else 0) if seg0 is None else np.asarray(seg0)
    xe, se = _windows(xbc, seg, X0, seg0)

    def provider(s, e):                                  # conv of rows [s, e) from their xBC rows + K-1 halo rows
        u, _ = conv_fwd(w, cb, xbc[s:e], xe[s:s + K - 1], seg[s:e], se[s:s + K - 1])
        return _split(u, H, P, G, N)

    y, hT, ctx = ssd_forward(None, dt, A_log, None, None, seg, dt_bias, D, h0, dt_min, dt_max, eng=eng, chunk=chunk,
                             bounds=bounds, provider=provider, dims=(P, G, N), retain_states=retain_states)
    ctx.update(block=dict(xbc=xbc, xe=xe, se=se, w=w, cb=cb, dims=dims, seg=seg))
    return y, hT, ctx


def block_backward(ybar, ctx, hfin_bar=None):
    """Exact adjoint of block_forward: xbc, X0, w, cb, dt, dt_bias, A_log, D, h0."""
    b = ctx["block"]
    xbc, xe, se, w, cb, seg = b["xbc"], b["xe"], b["se"], b["w"], b["cb"], b["seg"]
    K = w.shape[0]
    gxe = np.zeros(xe.shape)                             # cotangent of (X0, xbc) rows
    acc = dict(w=np.zeros(w.shape), cb=np.zeros(cb.shape))

    def consumer(s, e, xbar, Bbar, Cbar):                # conv adjoint of chunk [s, e); halo cotangent to earlier rows
        n = e - s
        ubar = np.concatenate([xbar.reshape(n, -1), Bbar.reshape(n, -1), Cbar.reshape(n, -1)], 1)
        xb, Wb, wb, cbb = conv_bwd(w, xbc[s:e], xe[s:s + K - 1], seg[s:e], se[s:s + K - 1], None, ubar, cb=cb)
        gxe[s + K - 1:e + K - 1] += xb
        gxe[s:s + K - 1] += Wb
        acc["w"] += wb
        acc["cb"] += cbb

    g = ssd_backward(ybar, ctx, hfin_bar, consumer=consumer)
    g.update(xbc=gxe[K - 1:], X0=gxe[:K - 1], w=acc["w"], cb=acc["cb"])
    return g


def retained_bytes(T, dims, K=4, chunk=CHUNK, bytes_act=2, retain_states=True):
    """Bytes kept between forward and backward. Naive unfused (conv saves xBC, scan saves u = (x, B, C)): xBC + u +
    states; fused: xBC + states. The upstream memory-efficient Mamba-2 path (mamba_split_conv1d_scan_combined) already
    recomputes the conv in its backward and keeps no u: against it the fused block saves 0 retained bytes (LIT-W3 §2.1);
    its gains there are the transient u / dxBC buffers, HBM passes and launches (SYS-W3 A9.4)."""
    H, P, G, N = dims
    Dc = H * P + 2 * G * N
    states = (-(-T // chunk)) * H * N * P * 4 if retain_states else 0
    u = x = T * Dc * bytes_act
    return dict(unfused=u + states, fused=states, u_bytes=u, state_bytes=states, xbc_bytes=x,
                reduction_excl_xbc=u / (u + states), reduction_incl_xbc=u / (x + u + states), reduction_vs_mem_eff=0.0)


# Per-program SRAM (KiB, bf16x1 / bf16x2) of the fused kernels, systems model SYS-W3 A9.1 (buffer lists; V0 reproduces
# impl/a8 sram_plan exactly). V1: u recomputed in K1f/K3f/K4f/K6f, conv adjoint in a separate kernel; V15: + B, C
# adjoint in K6f; V2: whole adjoint in K6f (BN_BWD = 16: does NOT fit); V2b8: V2 with 8-column backward J tiles.
FUSED_SRAM_KIB = {"V1": (180.4, 188.4), "V15": (184.4, 192.4), "V2": (200.4, 208.4), "V2b8": (178.4, 184.4)}
FUSED_FWD_SRAM_KIB = {"K1f": (83.5, 91.5), "K3f": (167.5, 179.5), "K4f": (74.5, 78.5)}


def variant(eng="bf16x1", limit_kib=192.0):
    """Largest fused backward that fits: V15 under bf16x1 (V2b8 only once an 8-column MMA is measured at >= 0.7 of the
    16-column rate), V1 under bf16x2."""
    i = 1 if eng == "bf16x2" else 0
    return next(v for v in ("V15", "V1") if FUSED_SRAM_KIB[v][i] <= limit_kib)


def plan(T, dims, K=4, chunk=CHUNK, budget_bytes=2 ** 30, batch=8, eng="bf16x1"):
    """Memory-capacity guard (fusion is not a speed play: SYS-W3 A9.7 roofline, V1 0.96-0.98x without overlap): fuse iff
    the naive layout's materialised u (batch*T*Dc bf16 per layer) exceeds the activation budget (1 GiB: T >= 16384 at
    batch 8). Below it the unfused reference runs (zero MAC regression at N = 1024 for batch*Dc*2 KiB <= 1 GiB). Fusion adds
    4K conv MACs per xBC element (5K with retain_states=False; 1.39 % of the scan at the production widths)."""
    H, P, G, N = dims
    r = retained_bytes(T, dims, K, chunk)
    conv_extra = 4 * K * T * (H * P + 2 * G * N)
    scan_macs = (-(-T // chunk)) * (2 * G * chunk * chunk * N + H * (3 * chunk * chunk * P + 2 * chunk * chunk * N
                                                                     + 6 * chunk * N * P))
    return dict(fuse=bool(batch * r["u_bytes"] > budget_bytes), variant=variant(eng), conv_extra_macs=conv_extra,
                scan_macs=scan_macs, mac_overhead=conv_extra / scan_macs, **r)
