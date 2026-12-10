"""
C2 precision engine: fused vs materialised evaluation of block-E2M1 weights
(+ low-rank delta) on the (1,8,7)-operand / binary32-accumulator matrix engine.

Everything is built on /workspace/claude-work/verify/float_formats.py:
    rn_1_8_7, matmul_1_8_7_acc32, ozaki_split_2_1_8_7, quantize_fp4_e2m1_block.

Layout (matches the quantiser, which blocks the LAST axis):
    C   : (M, d)   E2M1 codes in {0, +-.5, +-1, +-1.5, +-2, +-3, +-4, +-6}   (float32)
    Sc  : (M, B)   one (1,8,7) scale per block of 16 consecutive input columns, B = d/16
    What[j, 16b+l] = Sc[j, b] * C[j, 16b+l]      (exact real product, <= 10 significant bits)
    X   : (N, d)   forward input,   Z    = X What^T      (N, M)
    Zbar: (N, M)   output cotangent, Xbar = Zbar What     (N, d)
    A   : (s, d), B : (M, s), delta = alpha * B A.

Paths
    forward_saa            scale-AFTER-accumulate  (fused; codes are exact engine operands)
    forward_materialised   engine GEMM against W187 = rn_1_8_7(Sc*C)
    adjoint_sbr            scale-BEFORE-round      (fused; operand rn(Zbar*Sc), exact codes)
    adjoint_materialised   engine GEMM rn(Zbar) x rn(Sc*C)
    *_split2 / *_resid     two-GEMM variants (error-free splits)
    lowrank_forward        alpha * (X A^T) B^T through the engine
    merged_weight_187      rn_1_8_7(Sc*C + alpha*B A)
    fused_forward / merged_forward   combined statement of task 7

All "oracle" quantities are binary64; they are exact for What (10-bit products) and
accurate to ~d*2^-53 for the contractions, i.e. 2^-29 below the binary32 effects measured.

Contracts implemented here (u = 2^-8, u' = 1/257, u32 = 2^-24, gamma_n = n u32/(1 - n u32); no over/underflow;
every engine inner product is SOME fixed binary32 summation tree over its exact products).  The proofs are in the
precision worker's hand-off message to the coordinator; test_c2_precision_piece.py checks each line.
  T1  rn(s c) = s c (3k + r(k))/(3k) on 3-type codes |c| in {1.5,3,6}, exact otherwise; r = rn3k_residual;
      85/128 significands inexact (42 ties, 43 quarter-ulp non-ties), 17/64 of (k,c) pairs, max |eps| = 1/261 at k = 174.
  T2  |forward_saa - What rn(X)|          <= gamma_(d/16+15) |What||rn X|
      |forward_materialised - What rn(X)| <= (1/261)|What_R||rn X| + gamma_(d-1)|W187||rn X|      (first term attained)
  T3  |adjoint_sbr - Zbar What|           <= ((1+u+u32)(1+gamma_(M-1)) - 1) |Zbar||What|
      |adjoint_materialised - Zbar What|  <= ((1+u')(1+1/261)(1+gamma_(M-1)) - 1) |Zbar||What|
  T4  |lowrank_forward - alpha X A^T B^T| <= ((1+u')^4 (1+gamma_(d+s-1)) - 1) |alpha||X||A|^T|B|^T;
      bit-identical under A -> D A, B -> B D^-1, alpha -> 2^-q alpha (D, 2^q powers of two).
  T5  rn(fl32(w + delta)) == rn(w)  <=>  fl32(w + delta) in cell_187(rn(w))   (absorbed_closed_form).
  T7  fused_forward:  gamma_(d/16+16)|What||rn x| + ((1+u')^3(1+gamma_(d+s)) - 1)|alpha||B||A||rn x| + input term
      merged_forward: (u' + 1.01 u32 + gamma_(d-1)(1+u'))|What + alpha B A||rn x|               + input term
"""
from __future__ import annotations

import sys

_VERIFY = "/workspace/claude-work/verify"
if _VERIFY not in sys.path:
    sys.path.insert(0, _VERIFY)

import numpy as np
import float_formats as ff

BLOCK = 16
GRID = np.array([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
                 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
U8 = 2.0 ** -8            # unit roundoff of the (1,8,7) operand format (8-bit significand, RNE)
U8P = U8 / (1.0 + U8)     # sharp relative bound 1/257 for round-to-nearest
U32 = 2.0 ** -24          # unit roundoff of the binary32 accumulator
EPS_DEQ_MAX = 1.0 / 261.0  # exact maximum relative error of rn_1_8_7(s*c)  (k = 174, 3-type code)


def gamma(n: float, u: float = U32) -> float:
    """Higham's gamma_n = n u / (1 - n u)."""
    return n * u / (1.0 - n * u)


# ----------------------------------------------------------------------------------------------
# Task 1: the dequantisation rounding set, closed form
# ----------------------------------------------------------------------------------------------
def rn3k_residual(k) -> np.ndarray:
    """r(k) = RN8(3k) - 3k in integer units, k = 128..255 the scale significand (s = k/128 * 2^e).

    RN8 rounds the integer 3k (9 bits for k<=170, 10 bits for k>=171) to 8 significant bits, RNE.
        k odd                    : r = +1 if k = 1 (mod 4), -1 if k = 3 (mod 4)
        k = 2 (mod 4) and k>=174 : r = +2 if k = 2 (mod 8), -2 if k = 6 (mod 8)
        otherwise                : r = 0  (exact)
    """
    k = np.asarray(k, dtype=np.int64)
    r = np.zeros(k.shape, dtype=np.int64)
    odd = (k & 1) == 1
    r = np.where(odd & (k % 4 == 1), 1, r)
    r = np.where(odd & (k % 4 == 3), -1, r)
    hi2 = (k % 4 == 2) & (k >= 174)
    r = np.where(hi2 & (k % 8 == 2), 2, r)
    r = np.where(hi2 & (k % 8 == 6), -2, r)
    return r


def is_tie_k(k) -> np.ndarray:
    """True where s*c (3-type code) sits exactly on a (1,8,7) rounding midpoint."""
    k = np.asarray(k, dtype=np.int64)
    return (((k & 1) == 1) & (k <= 169)) | ((k % 4 == 2) & (k >= 174))


def is_three_type(c) -> np.ndarray:
    """Codes whose significand is 3 (|c| in {1.5, 3, 6}); the others are 0 or powers of two."""
    a = np.abs(np.asarray(c, dtype=np.float64))
    return (a == 1.5) | (a == 3.0) | (a == 6.0)


def scale_significand(s) -> tuple[np.ndarray, np.ndarray]:
    """s = (k/128) 2^e with integer k in [128, 255] (s must be a positive normal (1,8,7) number)."""
    m, e = np.frexp(np.asarray(s, dtype=np.float64))      # s = m 2^e, m in [0.5, 1)
    k = np.rint(m * 256.0).astype(np.int64)
    return k, (e - 1).astype(np.int64)


def dequant_rel_error_closed_form(k, c) -> np.ndarray:
    """eps(k, c) = (rn_1_8_7(s c) - s c) / (s c): r(k)/(3k) on 3-type codes, else 0."""
    k = np.asarray(k, dtype=np.int64)
    return np.where(is_three_type(c), rn3k_residual(k) / (3.0 * k), 0.0)


def _blockify(Sc: np.ndarray, d: int, block: int = BLOCK) -> np.ndarray:
    """(M, B) per-block scales -> (M, d) per-entry scales."""
    return np.repeat(np.asarray(Sc), block, axis=-1)[..., :d]


def quantize(G0: np.ndarray, block: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """Thin wrapper: returns (codes C, scales Sc).  NB: the first return value is the CODE, not
    the dequantised weight; a caller must form Sc[..., b, None] * C[..., 16b:16b+16]."""
    C, Sc = ff.quantize_fp4_e2m1_block(G0, block_size=block)
    return C, Sc.reshape(*np.shape(G0)[:-1], -1)


def dequant_exact(C: np.ndarray, Sc: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """What = Sc * C exactly (binary64 holds the <= 10-bit products without error)."""
    C64 = np.asarray(C, dtype=np.float64)
    return _blockify(np.asarray(Sc, dtype=np.float64), C64.shape[-1], block) * C64


def dequant_187(C: np.ndarray, Sc: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """W187 = rn_1_8_7(Sc * C): the materialised (1,8,7) weight (binary32 product is exact)."""
    C32 = np.asarray(C, dtype=np.float32)
    return ff.rn_1_8_7(_blockify(np.asarray(Sc, dtype=np.float32), C32.shape[-1], block) * C32)


def dequant_split(C: np.ndarray, Sc: np.ndarray, block: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """Error-free two-term split What = W_hi + W_lo, both exactly (1,8,7) numbers.
    W_lo is nonzero only on the rounding set and is a signed power of two there."""
    C32 = np.asarray(C, dtype=np.float32)
    p = _blockify(np.asarray(Sc, dtype=np.float32), C32.shape[-1], block) * C32   # exact in binary32
    hi = ff.rn_1_8_7(p)
    lo = p - hi                       # exact (multiple of ulp24(p), magnitude <= ulp8(p)/2)
    return hi, lo


def residual_scaled_codes(C: np.ndarray, Sc: np.ndarray, block: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """W_lo = Dres[:, b] * T with T = sign(c) |c|/3 on 3-type codes (0 elsewhere), T in {0,+-.5,+-1,+-2},
    and Dres = -r(k) 2^(e-7) a signed power of two (or 0) per (row, block): a second, power-of-two-scaled
    code matrix, so the residual contraction needs no operand rounding at all."""
    C64 = np.asarray(C, dtype=np.float64)
    T = np.where(is_three_type(C64), C64 / 3.0, 0.0).astype(np.float32)
    k, e = scale_significand(Sc)
    Dres = (-rn3k_residual(k) * np.ldexp(1.0, e - 7)).astype(np.float32)
    return T, Dres


# ----------------------------------------------------------------------------------------------
# Task 2: forward along the blocked axis
# ----------------------------------------------------------------------------------------------
def _block_products_fwd(X: np.ndarray, C: np.ndarray, block: int) -> np.ndarray:
    """t[b] = engine(X[:, blk b], C[:, blk b]^T), shape (B, N, M), binary32."""
    X = np.asarray(X, dtype=np.float32)
    C = np.asarray(C, dtype=np.float32)
    N, d = X.shape
    M = C.shape[0]
    B = d // block
    Xb = np.ascontiguousarray(X.reshape(N, B, block).transpose(1, 0, 2))     # (B, N, 16)
    Cb = np.ascontiguousarray(C.reshape(M, B, block).transpose(1, 2, 0))     # (B, 16, M)
    return ff.matmul_1_8_7_acc32(Xb, Cb)


def _scale_accumulate(T: np.ndarray, Sc: np.ndarray) -> np.ndarray:
    """Z = sum_b Sc[:, b] * T[b] in binary32, recursive (b = 0, 1, ...) summation,
    one rounded multiply and one rounded add per block (no FMA)."""
    Sc32 = np.asarray(Sc, dtype=np.float32)
    Z = np.zeros(T.shape[1:], dtype=np.float32)
    for b in range(T.shape[0]):
        Z += Sc32[:, b][None, :] * T[b]
    return Z


def forward_saa(X: np.ndarray, C: np.ndarray, Sc: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Scale-after-accumulate: Z = sum_b Sc[:, b] * engine(X_b, C_b^T).  Codes are exact operands."""
    return _scale_accumulate(_block_products_fwd(X, C, block), Sc)


def forward_materialised(X: np.ndarray, C: np.ndarray, Sc: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Z = engine(X, W187^T) with W187 = rn_1_8_7(Sc * C)."""
    return ff.matmul_1_8_7_acc32(np.asarray(X, dtype=np.float32), dequant_187(C, Sc, block).T)


def forward_saa_split2(X: np.ndarray, C: np.ndarray, Sc: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """SAA with a two-term (1,8,7) split of the input (2 GEMMs): input rounding drops to ~u^2."""
    hi, lo = ff.ozaki_split_2_1_8_7(np.asarray(X, dtype=np.float32))
    T = _block_products_fwd(hi, C, block) + _block_products_fwd(lo, C, block)
    return _scale_accumulate(T, Sc)


def forward_materialised_resid(X: np.ndarray, C: np.ndarray, Sc: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Materialised GEMM plus the exact residual GEMM  X W_lo^T  (W_lo exactly (1,8,7), sparse)."""
    hi, lo = dequant_split(C, Sc, block)
    X32 = np.asarray(X, dtype=np.float32)
    return ff.matmul_1_8_7_acc32(X32, hi.T) + ff.matmul_1_8_7_acc32(X32, lo.T)


# ----------------------------------------------------------------------------------------------
# Task 3: adjoint along the unblocked axis
# ----------------------------------------------------------------------------------------------
def _block_products_adj(P: np.ndarray, C: np.ndarray, block: int) -> np.ndarray:
    """P: (B, N, M) per-block left operands.  Returns (N, d) = concat_b engine(P[b], C[:, blk b])."""
    C = np.asarray(C, dtype=np.float32)
    M, d = C.shape
    B = d // block
    Cb = np.ascontiguousarray(C.reshape(M, B, block).transpose(1, 0, 2))     # (B, M, 16)
    out = ff.matmul_1_8_7_acc32(P, Cb)                                       # (B, N, 16)
    return np.ascontiguousarray(out.transpose(1, 0, 2)).reshape(P.shape[1], d)


def adjoint_sbr(Zbar: np.ndarray, C: np.ndarray, Sc: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Scale-before-round: Xbar[:, blk b] = engine(fl32(Zbar * Sc[:, b]), C[:, blk b]).
    The engine rounds the binary32 product once to (1,8,7); the codes are exact."""
    Zb = np.asarray(Zbar, dtype=np.float32)
    Sc32 = np.asarray(Sc, dtype=np.float32)
    P = Zb[None, :, :] * Sc32.T[:, None, :]                                  # (B, N, M) binary32
    return _block_products_adj(P, C, block)


def adjoint_materialised(Zbar: np.ndarray, C: np.ndarray, Sc: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Xbar = engine(Zbar, W187): operands rn(Zbar) and rn(Sc*C) -- two independent roundings."""
    return ff.matmul_1_8_7_acc32(np.asarray(Zbar, dtype=np.float32), dequant_187(C, Sc, block))


def adjoint_sbr_split2(Zbar: np.ndarray, C: np.ndarray, Sc: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """SBR with the error-free split fl32(Zbar*Sc) = hi + lo', lo = rn(lo') (2 GEMMs)."""
    Zb = np.asarray(Zbar, dtype=np.float32)
    Sc32 = np.asarray(Sc, dtype=np.float32)
    P = Zb[None, :, :] * Sc32.T[:, None, :]
    hi, lo = ff.ozaki_split_2_1_8_7(P)
    return _block_products_adj(hi, C, block) + _block_products_adj(lo, C, block)


def adjoint_materialised_split2(Zbar: np.ndarray, C: np.ndarray, Sc: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Materialised path with a two-term split of Zbar (2 GEMMs): still stuck at the W187 rounding."""
    hi, lo = ff.ozaki_split_2_1_8_7(np.asarray(Zbar, dtype=np.float32))
    W = dequant_187(C, Sc, block)
    return ff.matmul_1_8_7_acc32(hi, W) + ff.matmul_1_8_7_acc32(lo, W)


def adjoint_materialised_resid(Zbar: np.ndarray, C: np.ndarray, Sc: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Materialised GEMM + exact residual GEMM  Zbar W_lo  (removes the weight rounding only)."""
    hi, lo = dequant_split(C, Sc, block)
    Zb = np.asarray(Zbar, dtype=np.float32)
    return ff.matmul_1_8_7_acc32(Zb, hi) + ff.matmul_1_8_7_acc32(Zb, lo)


# ----------------------------------------------------------------------------------------------
# Task 4: low-rank path
# ----------------------------------------------------------------------------------------------
def lowrank_forward(X: np.ndarray, A: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
    """Y = fl32(alpha * engine(engine(X, A^T), B^T)).  Roundings: rn(X), rn(A), rn(H), rn(B) to (1,8,7);
    d-1 and s-1 binary32 adds; one binary32 multiply by alpha."""
    H = ff.matmul_1_8_7_acc32(np.asarray(X, dtype=np.float32), np.asarray(A, dtype=np.float32).T)
    Y = ff.matmul_1_8_7_acc32(H, np.asarray(B, dtype=np.float32).T)
    return np.float32(alpha) * Y


def lowrank_adjoint_x(Zbar: np.ndarray, A: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
    """Xbar_lr = fl32(alpha * engine(engine(Zbar, B), A))."""
    Hb = ff.matmul_1_8_7_acc32(np.asarray(Zbar, dtype=np.float32), np.asarray(B, dtype=np.float32))
    return np.float32(alpha) * ff.matmul_1_8_7_acc32(Hb, np.asarray(A, dtype=np.float32))


# ----------------------------------------------------------------------------------------------
# Task 5: absorption of the trainable delta into a merged (1,8,7) weight
# ----------------------------------------------------------------------------------------------
def merged_weight_187(C: np.ndarray, Sc: np.ndarray, A: np.ndarray, B: np.ndarray, alpha: float,
                      block: int = BLOCK) -> np.ndarray:
    """W187' = rn_1_8_7(fl32(Sc*C + alpha*B A)), the sum being formed in binary64 from unrounded factors."""
    delta = float(alpha) * (np.asarray(B, dtype=np.float64) @ np.asarray(A, dtype=np.float64))
    return ff.rn_1_8_7(dequant_exact(C, Sc, block) + delta)


def cell_187(f) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rounding cell of a (1,8,7) number f: rn_1_8_7(y) == f  iff  lo <= y <= hi (closed endpoints
    iff `closed`, i.e. iff the significand of f is even; open otherwise).  f = 0 is given the
    degenerate cell lo = hi = 0 (valid for |y| >= 2^-126)."""
    f64 = np.asarray(f, dtype=np.float64)
    a = np.abs(f64)
    nz = a > 0
    k, e = scale_significand(np.where(nz, a, 1.0))
    h_up = np.ldexp(1.0, e - 8)                               # half gap away from zero
    h_dn = np.where(k == 128, np.ldexp(1.0, e - 9), h_up)     # half gap toward zero (binade edge)
    lo_mag = a - h_dn
    hi_mag = a + h_up
    lo = np.where(f64 >= 0, lo_mag, -hi_mag)
    hi = np.where(f64 >= 0, hi_mag, -lo_mag)
    closed = (k % 2 == 0)
    return np.where(nz, lo, 0.0), np.where(nz, hi, 0.0), np.where(nz, closed, True)


def absorbed_closed_form(w, delta) -> np.ndarray:
    """Exact predicate for  rn_1_8_7(fl32(w + delta)) == rn_1_8_7(w)  (the delta is rounded away).
    With f = rn(w), rho = w - f in {0, +-ulp/4, +-ulp/2}:  absorbed  <=>  y = fl32(w + delta) in cell(f)."""
    w64 = np.asarray(w, dtype=np.float64)
    y = (w64 + np.asarray(delta, dtype=np.float64)).astype(np.float32).astype(np.float64)
    f = ff.rn_1_8_7(w64).astype(np.float64)
    lo, hi, closed = cell_187(f)
    inside = np.where(closed, (y >= lo) & (y <= hi), (y > lo) & (y < hi))
    return np.where(f == 0.0, y == 0.0, inside)


# ----------------------------------------------------------------------------------------------
# Task 7: combined operator  z = (What + alpha B A) x
# ----------------------------------------------------------------------------------------------
def fused_forward(X, C, Sc, A, B, alpha, block: int = BLOCK) -> np.ndarray:
    """SAA frozen term + engine low-rank term, added in binary32."""
    return forward_saa(X, C, Sc, block) + lowrank_forward(X, A, B, alpha)


def merged_forward(X, C, Sc, A, B, alpha, block: int = BLOCK) -> np.ndarray:
    """One engine GEMM against the merged (1,8,7) weight."""
    return ff.matmul_1_8_7_acc32(np.asarray(X, dtype=np.float32),
                                 merged_weight_187(C, Sc, A, B, alpha, block).T)


def fused_adjoint_x(Zbar, C, Sc, A, B, alpha, block: int = BLOCK) -> np.ndarray:
    """SBR frozen term + engine low-rank adjoint, added in binary32."""
    return adjoint_sbr(Zbar, C, Sc, block) + lowrank_adjoint_x(Zbar, A, B, alpha)


def merged_adjoint_x(Zbar, C, Sc, A, B, alpha, block: int = BLOCK) -> np.ndarray:
    """One engine GEMM  rn(Zbar) x W187'."""
    return ff.matmul_1_8_7_acc32(np.asarray(Zbar, dtype=np.float32),
                                 merged_weight_187(C, Sc, A, B, alpha, block))


# ----------------------------------------------------------------------------------------------
# Proven bound constants (statements T2-T7 in the module docstring)
# ----------------------------------------------------------------------------------------------
def c_saa(d: int, block: int = BLOCK) -> float:
    """|Z_SAA - What rn(X)| <= c_saa |What| |rn(X)|: (block-1) adds + 1 multiply + (B-1) adds."""
    return gamma(-(-d // block) + block - 1)      # ceil(d/16): the padded width (hunter J7 counterexample at d = 17)


def c_mat_acc(d: int) -> float:
    """binary32 accumulation constant of one length-d engine inner product (products are exact)."""
    return gamma(d - 1)


def c_sbr(M: int, zbar_is_187: bool = False) -> float:
    """|Xbar_SBR - Zbar What| <= c_sbr |Zbar| |What|."""
    rho = U8P if zbar_is_187 else U8 + U32
    return (1.0 + rho) * (1.0 + gamma(M - 1)) - 1.0


def c_adj_mat(M: int) -> float:
    """|Xbar_M - Zbar What| <= c_adj_mat |Zbar| |What|  (uniform; 1/261 only acts on the rounding set)."""
    return (1.0 + U8P) * (1.0 + EPS_DEQ_MAX) * (1.0 + gamma(M - 1)) - 1.0


def c_lowrank(d: int, s: int, include_input: bool = True) -> float:
    """|Y_hat - alpha B A x| <= c_lowrank |alpha| |B| |A| |x|.  Four (1,8,7) roundings (X, A, H, B),
    d-1 + s-1 binary32 adds and one binary32 multiply."""
    nr = 4 if include_input else 3
    return (1.0 + U8P) ** nr * (1.0 + gamma(d + s - 1)) - 1.0


def pad_to_block(X: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Zero-pad the last axis to a multiple of `block` (exact: zero inputs/codes add exact zeros)."""
    d = X.shape[-1]
    pad = (-d) % block
    if pad == 0:
        return X
    return np.concatenate([X, np.zeros(X.shape[:-1] + (pad,), dtype=X.dtype)], axis=-1)
