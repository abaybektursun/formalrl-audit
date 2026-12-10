"""B5 precision piece: certified Schatten-ladder upper bounds for sigma_1(G) and a Rump-type
certified lower bound for sigma_min(G), under the (1,8,7)/binary32 engine of verify/float_formats.py.

Every scalar post-processing step is done in binary64 with outward (nextafter) rounding, so the
returned nu_hat is a rigorous upper bound given assumptions (A1)-(A3) of the theorem:
 (A1) IEEE binary32 RN arithmetic with gradual underflow, no overflow (guaranteed by power-of-two
      prescaling below); (A2) each matrix-engine entry is an inner product evaluated in SOME binary
      tree of height <= h (h = K-1 is valid for every tree); products of two (1,8,7) numbers are exact
      in binary32 except in the subnormal range (absolute error <= 2^-150 per product);
 (A3) binary64 BLAS used for the O(m^2)/O(mn) Collatz-Wielandt matvecs obeys the standard model.
"""
from __future__ import annotations
import math
import sys
import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from float_formats import rn_1_8_7, matmul_1_8_7_acc32  # noqa: E402

U32 = 2.0 ** -24
U64 = 2.0 ** -53
U187 = 2.0 ** -8            # unit roundoff of (1,8,7) RN
U187_SHARP = 1.0 / 257.0    # sharp relative bound |rn(x)-x| <= |x|/257
ETA32 = 2.0 ** -150         # max abs error of a binary32 product in the subnormal range
INF = math.inf


def gam(k: int, u: float = U32) -> float:
    k = max(int(k), 0)
    assert k * u < 0.5, "gamma_k undefined"
    return up(k * u / (1.0 - k * u))


# ---- outward-rounded binary64 scalar helpers ---------------------------------------------------
def up(x: float) -> float:
    return float(np.nextafter(float(x), INF))


def dn(x: float) -> float:
    return float(np.nextafter(float(x), -INF))


def add_up(a, b):
    return up(a + b)


def mul_up(a, b):
    return up(a * b)


def div_up(a, b):
    return up(a / b)


def sqrt_up(a):
    return up(math.sqrt(a))


def fro_up64(X) -> float:
    """Rigorous upper bound on ||X||_F for a float32/float64 array (sum of squares in binary64)."""
    X = np.asarray(X, dtype=np.float64)
    s = float(np.sum(X * X))
    N = X.size + 1
    return sqrt_up(div_up(s, dn(1.0 - N * U64 / (1 - N * U64))))


def mirror(C: np.ndarray) -> np.ndarray:
    """Exact symmetrisation: copy the computed upper triangle into the lower one."""
    return (np.triu(C) + np.triu(C, 1).T).astype(C.dtype)


# ---- Collatz-Wielandt rigorous spectral-radius bounds for nonnegative matrices -------------------
def cw_sym(W, iters: int = 8) -> float:
    """Rigorous upper bound on rho(W) = ||W||_2 for a symmetric entrywise-nonnegative W.
    rho(W) <= max_i (Wx)_i / x_i for every x > 0 (W >= 0, no irreducibility needed)."""
    W = np.asarray(W, dtype=np.float64)
    m = W.shape[0]
    corr = 1.0 / dn(1.0 - (m + 2) * U64 / (1 - (m + 2) * U64))
    x = np.ones(m)
    best = INF
    for _ in range(iters):
        y = W @ x
        r = float(np.max(y / x))
        best = min(best, mul_up(up(r * (1 + 2 * U64)), corr))
        mx = float(np.max(y))
        if mx <= 0.0:
            return 0.0
        x = np.maximum(y / mx, 2.0 ** -40)
    return best


def cw_gram_abs(X, iters: int = 8) -> float:
    """Rigorous upper bound on rho(|X||X|^T) = || |X| ||_2^2 via matvecs with |X| (O(mn) each)."""
    A = np.abs(np.asarray(X, dtype=np.float64))
    m, n = A.shape
    corr = 1.0 / dn((1.0 - (m + 2) * U64 / (1 - (m + 2) * U64)) * (1.0 - (n + 2) * U64 / (1 - (n + 2) * U64)))
    x = np.ones(m)
    best = INF
    for _ in range(iters):
        y = A @ (A.T @ x)
        r = float(np.max(y / x))
        best = min(best, mul_up(up(r * (1 + 2 * U64)), corr))
        mx = float(np.max(y))
        if mx <= 0.0:
            return 0.0
        x = np.maximum(y / mx, 2.0 ** -40)
    return best


def spec_ub_signed_sym(D, iters: int = 8) -> float:
    """Rigorous ||D||_2 <= min(||D||_F, rho(|D|)) for symmetric D."""
    return min(fro_up64(D), cw_sym(np.abs(D), iters))


def spec_ub_rect(D) -> float:
    """Rigorous ||D||_2 <= min(||D||_F, sqrt(||D||_1 ||D||_inf)) for rectangular D."""
    A = np.abs(np.asarray(D, dtype=np.float64))
    m, n = A.shape
    c = 1.0 / dn(1.0 - (max(m, n) + 2) * U64 * 1.01)
    n1 = mul_up(float(np.max(A.sum(axis=0))), c)
    ninf = mul_up(float(np.max(A.sum(axis=1))), c)
    return min(fro_up64(D), sqrt_up(mul_up(n1, ninf)))


# ---- engine products with explicit tree-height bookkeeping ---------------------------------------
def engine_product(X, Y, mode: str = "E", chunk: int | None = None):
    """C = X @ Y in the engine.  mode 'E': operands rounded to (1,8,7), exact products, binary32
    accumulation (matmul_1_8_7_acc32).  mode 'S': plain binary32 GEMM (products rounded).
    chunk=b: K is split into ceil(K/b) slices, each an engine product (tree height <= b-1), and the slice
    results are added sequentially in binary32 -> total tree height <= (b-1) + (ceil(K/b)-1).
    Returns (C float32, h) where h bounds the summation-tree height of every entry."""
    K = X.shape[1]
    if mode == "E":
        mm = matmul_1_8_7_acc32
    else:
        def mm(a, b):
            return np.matmul(np.asarray(a, np.float32), np.asarray(b, np.float32), dtype=np.float32)
    if chunk is None or chunk >= K:
        return mm(X, Y), K - 1
    acc = None
    nc = 0
    for s in range(0, K, chunk):
        P = mm(X[:, s:s + chunk], Y[s:s + chunk, :])
        acc = P if acc is None else (acc + P).astype(np.float32)
        nc += 1
    return acc, (chunk - 1) + (nc - 1)


def fro32_sum(B):
    """Frobenius^2 in binary32: entrywise squares, row sums, total (tree height <= 2m-1 incl. squaring)."""
    B = np.asarray(B, np.float32)
    sq = (B * B).astype(np.float32)
    rows = np.sum(sq, axis=1, dtype=np.float32)
    return float(np.sum(rows, dtype=np.float32)), 1 + (B.shape[1] - 1) + (B.shape[0] - 1)


def _pow2_exp(x: float) -> int:
    return int(np.frexp(x)[1])


# ---- the certified ladder ------------------------------------------------------------------------
def certified_ladder(G, J: int, mode: str = "E", chunk: int | None = None, cw_iters: int = 8,
                     return_info: bool = False, gram=None):
    """Certified upper bound nu_hat >= sigma_1(G) from the Schatten-2p ladder, p = 2^(J+1):
    Gram C_0 = mirror(engine(G~ G~^T)), then J engine squarings with power-of-two renormalisation.
    Also returns the naive (un-inflated) value nu_naive = ||C_J||_F^(1/2^(J+1)) (rescaled)."""
    G = np.asarray(G, dtype=np.float32)
    m, n = G.shape
    assert m <= n
    f64 = float(np.sqrt(np.sum(G.astype(np.float64) ** 2)))
    if f64 == 0.0:
        return (0.0, 0.0, {}) if return_info else (0.0, 0.0)
    kG = _pow2_exp(f64)                       # 2^-kG ||G||_F in [1/2, 1)
    Gs64 = np.ldexp(G.astype(np.float64), -kG)
    Gt = rn_1_8_7(Gs64.astype(np.float32))    # G~ : (1,8,7) operand actually seen by the engine
    DG = Gs64 - Gt.astype(np.float64)         # exact in binary64
    dG = spec_ub_rect(DG) if np.any(DG) else 0.0
    if gram is None:
        C, hG = engine_product(Gt, Gt.T, mode="E", chunk=chunk)
    else:                                     # custom engine (e.g. explicit sequential tree): (C, h)
        C, hG = gram(Gt)
    C = mirror(C)
    gG = gam(hG)
    eG = add_up(mul_up(gG, cw_gram_abs(Gt, cw_iters)), m * n * 2 * ETA32)
    ks, a_terms, d_terms, hs, tops = [], [], [], [hG], []
    for j in range(J + 1):
        fC = float(np.sqrt(np.sum(C.astype(np.float64) ** 2)))
        k = min(_pow2_exp(fC), 0) if fC > 0 else 0   # scale UP only (exact in binary32)
        B = np.ldexp(C, -k).astype(np.float32)
        ks.append(k)
        tops.append(fro32_sum(B))
        if j == J:
            break
        if mode == "E":
            Bt = rn_1_8_7(B)
            D = B.astype(np.float64) - Bt.astype(np.float64)
            d = spec_ub_signed_sym(D, cw_iters) if np.any(D) else 0.0
            C, h = engine_product(Bt, Bt, mode="E", chunk=chunk)
            g = gam(h)
        else:
            Bt = B
            d = 0.0
            C, h = engine_product(Bt, Bt, mode="S", chunk=chunk)
            g = gam(h + 1)
        C = mirror(C)
        hs.append(h)
        a = add_up(mul_up(g, cw_sym(np.abs(Bt), cw_iters) ** 2 * (1 + 4 * U64)), m * m * 2 * ETA32)
        a_terms.append(a)
        d_terms.append(d)
    nus = []
    for Jc in range(J + 1):
        S32, hF = tops[Jc]
        phi = sqrt_up(div_up(S32, dn(1.0 - gam(hF))))       # >= ||B_J||_F >= ||B_J||_2
        naive = math.sqrt(S32)
        for j in range(Jc - 1, -1, -1):
            sc = 2.0 ** ks[j + 1]
            phi = add_up(sqrt_up(add_up(phi * sc, a_terms[j])), d_terms[j])
            naive = math.sqrt(naive * sc)
        lam = add_up(phi * 2.0 ** ks[0], eG)                 # >= sigma_1(G~)^2
        nu_hat = (2.0 ** kG) * add_up(sqrt_up(lam), dG)
        nu_naive = (2.0 ** kG) * math.sqrt(naive * 2.0 ** ks[0])
        nus.append((nu_hat, nu_naive))
    nu_hat, nu_naive = nus[J]
    if return_info:
        info = dict(kG=kG, ks=ks, a=a_terms, d=d_terms, eG=eG, dG=dG, hs=hs, p=2 ** (J + 1), all=nus)
        return nu_hat, nu_naive, info
    return nu_hat, nu_naive


def schatten(G, p: int) -> float:
    """Exact (binary64 SVD) Schatten-2p norm (sum sigma^(2p))^(1/2p)."""
    s = np.linalg.svd(np.asarray(G, np.float64), compute_uv=False)
    return float(s[0] * np.sum((s / s[0]) ** (2 * p)) ** (1.0 / (2 * p)))


# ---- certified lower bound via shifted binary32 Cholesky (Rump-type) -----------------------------
def chol_right_looking(M, dtype=np.float32):
    """Right-looking Cholesky in `dtype` (upper R, R^T R = M); None on a non-positive pivot.
    Entry r_ij = (m_ij - sum_k r_ki r_kj)/r_ii is an inner product of length <= m evaluated
    sequentially in working precision -> Higham Thm 10.3: |R^T R - M| <= gamma_{m+1} |R^T||R|."""
    A = np.array(M, dtype=dtype, copy=True)
    m = A.shape[0]
    R = np.zeros_like(A)
    for k in range(m):
        piv = A[k, k]
        if not (piv > 0) or not np.isfinite(piv):
            return None
        rkk = dtype(np.sqrt(piv))
        R[k, k] = rkk
        row = (A[k, k + 1:] / rkk).astype(dtype)
        R[k, k + 1:] = row
        A[k + 1:, k + 1:] = (A[k + 1:, k + 1:] - np.outer(row, row).astype(dtype)).astype(dtype)
    return R


def chol32_right_looking(M):
    return chol_right_looking(M, np.float32)


def lmin_cert_from_shift(C0, s: float, dtype=np.float32):
    """If Cholesky (in `dtype`) of fl(C0 - s I) completes: return the rigorous lower bound
    lambda_min(C0) >= s - gamma'_{m+1} tr|M| - u max_i |C0_ii - s|  (gamma' = gamma/(1-gamma)); else None."""
    u = U32 if dtype == np.float32 else U64
    C0 = np.asarray(C0, dtype)
    m = C0.shape[0]
    M = C0.copy()
    di = np.arange(m)
    sw = dtype(s)
    M[di, di] = (C0[di, di] - sw).astype(dtype)
    R = chol_right_looking(M, dtype)
    if R is None or not np.all(np.isfinite(R)):
        return None
    g = gam(m + 1, u)
    gp = div_up(g, dn(1.0 - g))
    tr = up(float(np.sum(np.abs(M[di, di].astype(np.float64)))) * (1 + (m + 1) * U64 * 1.01))
    eM = mul_up(u, float(np.max(np.abs(C0[di, di].astype(np.float64) - float(sw)))))
    return dn(dn(float(sw) - mul_up(gp, tr)) - eM)


def certified_sigma_min(G, chunk: int | None = None, iters: int = 40, cw_iters: int = 8, prec: str = "32"):
    """Certified l_0 <= sigma_min(G) (G m x n, m <= n) from a Gram of the (1,8,7) operand G~ plus a
    shifted Cholesky.  prec='32': engine Gram (binary32 accumulation) + binary32 Cholesky.
    prec='64': exact (1,8,7) products accumulated in binary64 + binary64 Cholesky (reference route).
    Returns (l0, info); l0 = 0.0 means 'no certificate' (never a wrong positive bound)."""
    G = np.asarray(G, np.float32)
    m, n = G.shape
    f64 = float(np.sqrt(np.sum(G.astype(np.float64) ** 2)))
    kG = _pow2_exp(f64)
    Gs64 = np.ldexp(G.astype(np.float64), -kG)
    Gt = rn_1_8_7(Gs64.astype(np.float32))
    DG = Gs64 - Gt.astype(np.float64)
    dG = spec_ub_rect(DG) if np.any(DG) else 0.0
    if prec == "32":
        C, hG = engine_product(Gt, Gt.T, mode="E", chunk=chunk)
        eG = add_up(mul_up(gam(hG), cw_gram_abs(Gt, cw_iters)), m * n * 2 * ETA32)
        dtype = np.float32
    else:
        G64 = Gt.astype(np.float64)
        C = G64 @ G64.T
        hG = n - 1
        eG = add_up(mul_up(gam(hG, U64), cw_gram_abs(Gt, cw_iters)), m * n * 2.0 ** -1074)
        dtype = np.float64
    C = mirror(C)
    lo, hi = 0.0, float(np.max(np.diag(C)))
    best = -INF
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lb = lmin_cert_from_shift(C, mid, dtype)
        if lb is None:
            hi = mid
        else:
            lo = mid
            best = max(best, lb)
    lam_lb = dn(best - eG) if best > -INF else -INF
    info = dict(eG=eG, dG=dG, lam_lb_C=best, kG=kG, hG=hG)
    if lam_lb <= 0:
        return 0.0, info
    l0s = dn(dn(math.sqrt(lam_lb)) * (1 - 2 * U64)) - dG
    return max(0.0, (2.0 ** kG) * dn(l0s)), info


def gram_sequential32(Gt):
    """Gram with an explicit sequential binary32 tree (height n-1): acc += g_k g_k^T, k = 0..n-1."""
    Gt = np.asarray(Gt, np.float32)
    m, n = Gt.shape
    acc = np.zeros((m, m), np.float32)
    for k in range(n):
        acc = (acc + np.outer(Gt[:, k], Gt[:, k]).astype(np.float32)).astype(np.float32)
    return acc, n - 1


# ---- cost model (Gate 3) -------------------------------------------------------------------------
def cost_model(N: int, J: int, P: int = 4):
    """m = N/4, n = N.  FLOPs: Gram 2 m^2 n + J squarings 2 m^3.  Peak workspace bytes:
    G operand (1,8,7) 2mn + C_j fp32 4m^2 + rounded operand 2m^2 + C_{j+1} fp32 4m^2 = 2mn + 10 m^2.
    Wire scalars: only the Gram is sharded (all-reduce of the packed triangle): 2(P-1) m(m+1)/2."""
    m, n = N // 4, N
    return dict(m=m, n=n, flops=2 * m * m * n + 2 * J * m ** 3, bytes=2 * m * n + 10 * m * m,
                wire=2 * (P - 1) * m * (m + 1) // 2, stage_flops=4 * m * m * n + 2 * m ** 3 + 2 * m * m + 2 * m * n)


# ---- test-matrix generators ----------------------------------------------------------------------
def make_G(m, n, kind="gauss", kappa=1e2, rng=None, in187=True):
    rng = np.random.default_rng(0) if rng is None else rng
    if kind == "gauss":
        G = rng.standard_normal((m, n))
    else:
        U, _ = np.linalg.qr(rng.standard_normal((m, m)))
        V, _ = np.linalg.qr(rng.standard_normal((n, m)))
        if kind == "flat":
            s = np.ones(m)
        elif kind == "geom":
            s = kappa ** (-np.arange(m) / max(m - 1, 1))
        elif kind == "cluster":          # top 8 singular values equal, rest geometric
            s = np.concatenate([np.ones(min(8, m)), 0.5 * kappa ** (-np.arange(m - min(8, m)) / max(m - 9, 1))])
        elif kind == "rank1noise":
            s = np.concatenate([[1.0], 1e-3 * np.ones(m - 1)])
        else:
            raise ValueError(kind)
        G = (U * s) @ V.T
    G = G.astype(np.float32)
    return rn_1_8_7(G) if in187 else G
