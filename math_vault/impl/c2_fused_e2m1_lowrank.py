"""C2 drop-in (THM-C2): fused block-E2M1 + thin low-rank contractions, tiled forward / adjoint / dispatch.

Per routed bucket r (rows X_r of the layer input), frozen What[j, 16b+l] = scales[j, b] * codes[j, 16b+l]:
    Z, T          = fused_forward(X_r, codes, scales, B, A, alpha)          Z = X_r What^T + alpha (X_r A^T) B^T
    Xb, Ab, Bb, ab = fused_adjoint(Zbar, X_r, codes, scales, B, A, alpha, T)
        Xb = Zbar What + alpha P A,  P = Zbar B,  Ab = alpha P^T X_r,  Bb = alpha Zbar^T T,  ab = <P, T>
    dispatch(N_r, d, M, s, mode) -> 'F' (fused) | 'M' (materialise W for this bucket) | None (empty bucket)
Shapes: X_r (N_r, d), codes (M, d) on the E2M1 grid, scales (M, ceil(d/16)), A (s, d), B (M, s), Zbar (N_r, M).
d % 16 != 0 is the zero-padded-weight-columns case (THM-C2 Prop 8.5): pad codes are 0, nothing else changes.
No M x d object is ever formed (Thm 4.2); the low-rank part goes through T = X_r A^T and P = Zbar B (Lemma 7.2).

mode='engine': (1,8,7) operand casts (RNE) at every tile load, codes exact, binary32 accumulators/epilogues
               -- the THM-C2 Part II machine; forward = scale-AFTER-accumulate (Thm II.2a), X-adjoint =
               scale-BEFORE-round (Thm II.3a).   mode='fp64': same loop nest in binary64 (oracle mode).
               Bound constants below take binary32 inputs (u' per operand rounding; binary64 inputs: u + u32).
Tile loop nests are written 1-to-1 for a tile language: every tile has a fixed shape (masked, zero-filled
loads), every loop has a shape-static trip count, and no inner loop contains a data-dependent branch.
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------------------------------------ constants
BLOCK = 16                                   # E2M1 block: input columns per (1,8,7) scale
BLOCK_M, BLOCK_N, BLOCK_K = 64, 128, 128     # E2M1 kernels: bucket rows, output features, input columns (16 | BK)
BLOCK_S = 32                                 # rank chunk of the low-rank epilogues (SRAM independent of s)
GEMM_M, GEMM_N, GEMM_K = 64, 64, 128         # thin products T, P, Abar, Bbar
SRAM_LIMIT = 192 * 1024                      # bytes of per-tile working SRAM
U = 2.0 ** -8                                # (1,8,7) unit roundoff (8-bit significand, RNE)
U_P = 1.0 / 257.0                            # sharp relative bound u/(1+u) for binary32 -> (1,8,7)
U32 = 2.0 ** -24                             # binary32 unit roundoff


def gamma(n: float) -> float:
    """Higham gamma_n = n u32 / (1 - n u32) (n <= 0 -> 0)."""
    return max(n, 0) * U32 / (1.0 - max(n, 0) * U32)


def c_saa(d: int) -> float:
    """Thm II.2a: |Z_frozen - What rn(X)| <= c_saa(d) |What||rn X|, = gamma_(d/16+15) (16 | d)."""
    return gamma(-(-d // BLOCK) + BLOCK - 1)


def c_fwd(d: int, s: int) -> tuple[float, float]:
    """Thm II.7 (fused, vs the exact operator on rn X):  |Z - (What + aBA) rn X| <= c1 |What||rn X| + c2 |a||B||A||rn X|."""
    return gamma(-(-d // BLOCK) + BLOCK), (1 + U_P) ** 3 * (1 + gamma(d + s)) - 1


def c_sbr(M: int, zbar_is_187: bool = False) -> float:
    """Thm II.3a: |Xbar_frozen - Zbar What| <= c_sbr(M) |Zbar||What|."""
    return (1 + (U_P if zbar_is_187 else U + U32)) * (1 + gamma(M - 1)) - 1


def c_thin(k1: int, k2: int) -> float:
    """Two chained engine products with 4 operand roundings, inner lengths k1, k2, one binary32 alpha-multiply
    (Thm II.4 argument): alpha P A (k1 = M, k2 = s), Abar (M, N_r), Bbar (d, N_r)."""
    return (1 + U_P) ** 4 * (1 + gamma(k1 + k2 - 1)) - 1


def c_alpha_bar(M: int, d: int, n: int, s: int) -> float:
    """|ab - <Zbar B, X A^T>| <= c * sum |Zbar||B| . |X||A|^T  (4 roundings, trees M-1, d-1, product, n s - 1)."""
    return (1 + U_P) ** 4 * (1 + gamma(M + d + n * s - 2)) - 1


def sram_bytes(bm=BLOCK_M, bn=BLOCK_N, bk=BLOCK_K, bs=BLOCK_S, gm=GEMM_M, gn=GEMM_N, gk=GEMM_K) -> dict:
    """Per-tile working SRAM in engine mode, no buffer reuse assumed: (1,8,7) operand 2 B, code 1/2 B, scale 2 B,
    binary32 accumulator / staging 4 B.
      fwd  = X 2*bm*bk + codes bk*bn/2 + scales 2*bn*bk/16 + acc 4*bm*bn + 16-wide partial 4*bm*bn
             + low-rank acc 4*bm*bn + T chunk 4*bm*bs + B chunk 2*bn*bs
      adj  = Zbar 4*bm*bn + scaled operand 2*bm*bn + codes bn*bk/2 + scales 2*bn*bk/16 + acc 4*bm*bk
             + 16-wide partial 4*bm*16 + low-rank acc 4*bm*bk + P chunk 4*bm*bs + A chunk 2*bs*bk
      gemm = 4*gm*gk + 4*gk*gn + acc 4*gm*gn + partial 4*gm*gn
    Defaults (64, 128, 128, 32 | 64, 64, 128): fwd 138 KiB, adj 142 KiB, gemm 96 KiB."""
    nbk = bk // BLOCK
    fwd = 2 * bm * bk + bk * bn // 2 + 2 * bn * nbk + 12 * bm * bn + 4 * bm * bs + 2 * bn * bs
    adj = 6 * bm * bn + bn * bk // 2 + 2 * bn * nbk + 8 * bm * bk + 64 * bm + 4 * bm * bs + 2 * bs * bk
    return {"fwd": fwd, "adj": adj, "gemm": 4 * gm * gk + 4 * gk * gn + 8 * gm * gn}


def check_sram(*tiles) -> None:
    worst = max(sram_bytes(*tiles).values())
    assert worst <= SRAM_LIMIT, f"tile working set {worst} B > {SRAM_LIMIT} B"


# ------------------------------------------------------------------------------------------------ dispatch
# Thm III.2 / Lemma III.1 (FLOP model of verify/c2_cost_model.py, c_W = 2Mds + 2Md, q = nb/d): materialise iff
#   inference   : nu * N_r * (M nb + 2 s (M+d))              >  c_W
#   training    : N_r * (2 M nb + 6 s (M+d) - 2 M d)         >  remat c_W + 4 s M d   (dense M x d cotangent; never
#                                                                                       if the slope is <= 0)
#   training_mf : N_r * (2 M nb + 2 s (M+d))                 >  remat c_W              (dense W, thin cotangents)
# Copy-paste guards (largest N_r that stays fused; None = never materialise), remat = 2, nu = 1:
THRESHOLDS = {   # (d = M, s) -> {mode: N_r guard};  "training" (dense cotangent) is None for every s <= 160 here
    (1024, 8): {"inference": 192, "training": None, "training_mf": 230},
    (1024, 32): {"inference": 352, "training": None, "training_mf": 528},
    (2880, 8): {"inference": 244, "training": None, "training_mf": 264},
    (2880, 32): {"inference": 617, "training": None, "training_mf": 779},
    (4096, 8): {"inference": 256, "training": None, "training_mf": 271},
    (4096, 32): {"inference": 704, "training": None, "training_mf": 844},
}


def dispatch(N_r: int, d: int, M: int, s: int, mode: str = "inference", nu: int = 1, remat: int = 2):
    """Per-bucket argmin over {F, M}: exact integer test, O(1), provably never worse than either pure strategy."""
    if N_r <= 0:
        return None
    nb, Md = -(-d // BLOCK), M * d
    cW = 2 * Md * s + 2 * Md if s > 0 else Md
    if mode == "inference":
        slope, fixed = nu * (M * nb + 2 * s * (M + d)), cW
    elif mode == "training":
        slope, fixed = 2 * M * nb + 6 * s * (M + d) - 2 * Md, remat * cW + 4 * s * Md
    elif mode == "training_mf":
        slope, fixed = 2 * M * nb + 2 * s * (M + d), remat * cW
    else:
        raise ValueError(mode)
    return "M" if slope > 0 and N_r * slope > fixed else "F"


# ------------------------------------------------------------------------------------------------ primitives
def rn187(x) -> np.ndarray:
    """binary32 -> (1,8,7) round-to-nearest-even (bit trick), float32 container; NaN preserved, no host branch."""
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    b = x32.view(np.uint32)
    r = ((b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)
    return np.where(np.isnan(x32), x32, r)


def _f64(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


_MODES = {"engine": (rn187, np.float32), "fp64": (_f64, np.float64)}


def _ld(a, r0, c0, h, w, dt):
    """Masked tile load: a[r0:r0+h, c0:c0+w], zero-filled to the fixed tile shape (h, w)."""
    t = np.zeros((h, w), dt)
    blk = a[r0:r0 + h, c0:c0 + w]
    t[:blk.shape[0], :blk.shape[1]] = blk
    return t


def _r16(v: int) -> int:
    return max(BLOCK, -(-v // BLOCK) * BLOCK)


def _gemm(a, b, cast, dt):
    """C = cast(a) @ cast(b): (GEMM_M, GEMM_N, GEMM_K) tiles, accumulator dtype dt (binary32 in engine mode)."""
    m, k = a.shape
    n = b.shape[1]
    out = np.zeros((m, n), dt)
    for m0 in range(0, m, GEMM_M):
        for n0 in range(0, n, GEMM_N):
            acc = np.zeros((GEMM_M, GEMM_N), dt)
            for k0 in range(0, k, GEMM_K):
                acc = acc + cast(_ld(a, m0, k0, GEMM_M, GEMM_K, dt)) @ cast(_ld(b, k0, n0, GEMM_K, GEMM_N, dt))
            out[m0:m0 + GEMM_M, n0:n0 + GEMM_N] = acc[:min(GEMM_M, m - m0), :min(GEMM_N, n - n0)]
    return out


def _setup(mode, n, M, d, s, tiles):
    cast, dt = _MODES[mode]
    bm, bn, bk = tiles
    assert bk % BLOCK == 0
    bm, bn, bk = min(bm, _r16(n)), min(bn, _r16(M)), min(bk, _r16(d))     # launch-time tile choice (host side)
    if mode == "engine":
        check_sram(bm, bn, bk)
    return cast, dt, bm, bn, bk


# ------------------------------------------------------------------------------------------------ forward
def fused_forward(X_r, codes, scales, B, A, alpha, mode="engine", T=None, tiles=(BLOCK_M, BLOCK_N, BLOCK_K)):
    """Z = X_r What^T + alpha T B^T, T = X_r A^T (returned for the adjoint: the 'full' saved state)."""
    n, d = X_r.shape
    M, s = codes.shape[0], A.shape[0]
    cast, dt, bm, bn, bk = _setup(mode, n, M, d, s, tiles)
    if T is None:
        T = _gemm(X_r, A.T, cast, dt)                                     # thin pass  (N_r x s)
    al = dt(alpha)
    Z = np.zeros((n, M), dt)
    for m0 in range(0, n, bm):
        for n0 in range(0, M, bn):
            acc = np.zeros((bm, bn), dt)                                  # binary32 accumulator tile
            for k0 in range(0, d, bk):
                x = cast(_ld(X_r, m0, k0, bm, bk, dt))                    # (1,8,7) operand cast at load
                c = _ld(codes, n0, k0, bn, bk, dt)                        # codes: exact operands
                sc = _ld(scales, n0, k0 // BLOCK, bn, bk // BLOCK, dt)
                for b in range(bk // BLOCK):
                    l = slice(BLOCK * b, BLOCK * (b + 1))
                    acc = acc + sc[:, b] * (x[:, l] @ c[:, l].T)          # scale AFTER the 16-wide accumulate
            lr = np.zeros((bm, bn), dt)
            for s0 in range(0, s, BLOCK_S):                               # low-rank epilogue through T
                lr = lr + cast(_ld(T, m0, s0, bm, BLOCK_S, dt)) @ cast(_ld(B, n0, s0, bn, BLOCK_S, dt)).T
            acc = acc + al * lr
            Z[m0:m0 + bm, n0:n0 + bn] = acc[:min(bm, n - m0), :min(bn, M - n0)]
    return Z, T


# ------------------------------------------------------------------------------------------------ adjoint
def fused_adjoint(Zbar, X_r, codes, scales, B, A, alpha, T=None, mode="engine", tiles=(BLOCK_M, BLOCK_N, BLOCK_K)):
    """Returns (Xbar, Abar, Bbar, alpha_bar). T = None recomputes T = X_r A^T ('lean' saved state)."""
    n, d = X_r.shape
    M, s = codes.shape[0], A.shape[0]
    cast, dt, bm, bn, bk = _setup(mode, n, M, d, s, tiles)
    if T is None:
        T = _gemm(X_r, A.T, cast, dt)
    al = dt(alpha)
    P = _gemm(Zbar, B, cast, dt)                                          # P = Zbar B   (N_r x s)
    Xb = np.zeros((n, d), dt)
    for m0 in range(0, n, bm):
        for k0 in range(0, d, bk):
            acc = np.zeros((bm, bk), dt)
            for n0 in range(0, M, bn):                                    # reduction over output features
                zb = _ld(Zbar, m0, n0, bm, bn, dt)
                c = _ld(codes, n0, k0, bn, bk, dt)
                sc = _ld(scales, n0, k0 // BLOCK, bn, bk // BLOCK, dt)
                for b in range(bk // BLOCK):
                    l = slice(BLOCK * b, BLOCK * (b + 1))
                    acc[:, l] = acc[:, l] + cast(zb * sc[:, b]) @ c[:, l]  # scale BEFORE the operand round
            lr = np.zeros((bm, bk), dt)
            for s0 in range(0, s, BLOCK_S):                               # low-rank epilogue through P
                lr = lr + cast(_ld(P, m0, s0, bm, BLOCK_S, dt)) @ cast(_ld(A, s0, k0, BLOCK_S, bk, dt))
            acc = acc + al * lr
            Xb[m0:m0 + bm, k0:k0 + bk] = acc[:min(bm, n - m0), :min(bk, d - k0)]
    Abar = al * _gemm(P.T, X_r, cast, dt)                                 # alpha P^T X_r  (s x d)
    Bbar = al * _gemm(np.asarray(Zbar).T, T, cast, dt)                    # alpha Zbar^T T (M x s)
    ab = dt(0)
    for m0 in range(0, n, GEMM_M):                                        # alpha_bar = <P, T>, binary32 reduction
        ab = ab + np.sum(P[m0:m0 + GEMM_M] * T[m0:m0 + GEMM_M], dtype=dt)
    return Xb, Abar, Bbar, ab
