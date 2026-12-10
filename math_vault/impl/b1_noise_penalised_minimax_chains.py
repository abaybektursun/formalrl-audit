"""Polar factor Q = U V^T of G (m x n, m <= n) on a (1,8,7)-operand / binary32-accumulate matrix engine (THM-B1).

Drop-in. Scheme S_R ("round once, centred", THM-B1 Sec. 2): per quintic stage, with X~ = rn(X),
    A = X~ X~^T,  R = A - c0 I,  M = g1 R + g2 R R,  X+ = g0 X~ + M X~
i.e. 2 rectangular (m x m x n) + 1 square (m^3) engine GEMM, exactly like the textbook Newton-Schulz stage, but
the rounding error scales with the spectral spread around c0 instead of with |c3| + |c5|: orthogonality floor
~ups^2 (ups = omega u, u = 2^-8) instead of ~2 ups. Coefficients below are pre-solved noise-penalised greedy
chains (THM-B1 Thm 1/3, calibrated omega = 0.5); measured max|sigma_i - 1| ~ 1.5e-6 .. 3.7e-6.

    Q, info = polar_187(G, kappa=100.0)            # kappa >= sigma_1/sigma_min (an assumption the caller supplies)
    Q, info = polar_187(G, rho0=0.02, nu=nu)       # or a certified design floor rho0 <= sigma_min/nu, nu >= sigma_1
    Q = polar_fp64(G, rho0)                        # binary64 reference path (closed-form optimal cubics), < 1e-12

Guards (copy-paste): default safe=True runs a binary32 prefix (tabulated quintics from 1e-3 / 1e-4, then closed-form
optimal cubics) until rho >= safe_floor(m) = max(1/160, 2 sqrt(m)/257): below it one rounding rn(X) can erase the
smallest singular value of an adversarial (tie-coherent) input, e.g. X0 = F + theta 1 s^T with rn(X0) = F of rank m-1
(kill B2-K3). safe=False starts the engine at RHO_ENGINE_MIN = 1/160 (calibrated S_R window, THM-B1 Table 10.1):
faster, correct for generic inputs, not certified. nu MUST be >= sigma_1 (kill B1-K3: a 1e-6..5e-4 under-estimate makes quintic chains diverge);
the default nu is a certified binary32 Frobenius upper bound.
Tiles: BLOCK_M = BLOCK_N = 128, BLOCK_K = 128 -> SRAM per tile = 2*(BM*BK + BK*BN) [two 16-bit operand tiles]
+ 4*BM*BN [binary32 accumulator] = 128 KiB <= 192 KiB.  No data-dependent branches inside the tile loops.
"""
from __future__ import annotations

import math

import numpy as np

F32 = np.float32
U187 = 2.0 ** -8                    # unit roundoff of round-to-nearest (1,8,7) (8-bit significand)
U32 = 2.0 ** -24
BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 128
SRAM_LIMIT = 192 * 1024
RHO_ENGINE_MIN = 1.0 / 160.0
# Accumulator model (THM-B9): guards above depend only on the RNE operand conversion; SR_TABLE eps is calibrated for
# "rn" and promoted tensor-core tiles "tc_<ARCH>". On a whole-K MMA chain "tc_<ARCH>_chain" the coherent Gram
# truncation bias sets an orthogonality floor ~ gam(h_acc(n))/2 (B9-K2: 1.3e-4 at n = 32768), reported in eps_model.
ACC_MODEL = "tc_A100_chain"          # safe default, as impl/b5 and impl/b2; "rn" / "tc_<ARCH>" (promoted) report SR_TABLE eps
# e4m3 (THM-B11): "fp8" runs middle stages FP8_STAGES[key] (never the last) on X~ = q8(X), q8(M) (one power-of-two lattice);
# eps_model -> max(eps, FP8_EPS[key]) (calibrated Lemma R8: omega 0.5, alpha 1; worst over m <= n in 4096..FP8_MAX_N, promoted
# or MXFP8 chain); polar drift +~u8. Refused on Hopper fp8 (F = 13), n < FP8_MIN_N (unfused quantisation: 1.14x slower).
OPERAND_FMT, FP8_ACC, FP8_MIN_N, FP8_MAX_N = "bf16", "tc_B200fp8_chain", 4096, 32768   # MXFP8 tcgen05: K chain, F = 25
FP8_STAGES = {1 / 160: (6,), 1 / 128: (5,), 1 / 64: (3, 4), 1 / 32: (2, 3), 1 / 16: (1, 2, 3), 1 / 8: (1, 2), 1 / 4: (0, 1, 2)}
FP8_EPS = {1 / 160: 6.3e-5, 1 / 128: 9.6e-5, 1 / 64: 1.53e-4, 1 / 32: 8.6e-4, 1 / 16: 1.26e-3, 1 / 8: 2.46e-4, 1 / 4: 4.09e-4}

# rho0 key -> (calibrated eps after the chain, stages (g0, g1, g2, c0) of S_R), designed for sigma in [rho0, 1].
SR_TABLE = {
    1 / 160: (4.263182e-06, (
        (1.2959802, -2.5598624, -0.0, 0.5019643), (1.151855, -2.9620454, 1.4077998, 0.50197697),
        (0.4553891, -3.3863962, 7.247108, 0.5020379), (0.45469013, -3.0412264, 8.168324, 0.5025753),
        (0.8147795, -2.6174119, 6.001864, 0.5097688), (1.2261801, -1.3766124, 1.9854399, 0.5959762),
        (1.0428317, -0.569516, 0.46560788, 0.91920817), (1.0001752, -0.5002672, 0.37533355, 0.9996495))),
    1 / 128: (5.607775e-06, (
        (1.2475413, -2.7218115, 0.534694, 0.5019722), (0.6449641, -3.5453894, 5.225623, 0.50201213),
        (0.4139636, -3.0773246, 8.395282, 0.5023139), (0.69697577, -2.7799695, 6.749631, 0.50615364),
        (1.187765, -1.7167637, 2.8638058, 0.5562121), (1.0877426, -0.65583295, 0.58803254, 0.843675),
        (1.0008445, -0.5012751, 0.3765943, 0.99831325))),
    1 / 64: (4.1084186e-06, (
        (0.39732388, -3.2623959, 8.034326, 0.5020485), (0.4698613, -3.0272543, 8.083055, 0.5026932),
        (0.85408133, -2.5563498, 5.74024, 0.5114089), (1.2265035, -1.2782315, 1.7575346, 0.6121269),
        (1.0328829, -0.5524095, 0.44263324, 0.9371226), (1.0001119, -0.50017196, 0.3752145, 0.9997761))),
    1 / 32: (4.9138876e-06, (
        (0.42618576, -3.0667038, 8.327461, 0.5023842), (0.7342251, -2.731557, 6.518358, 0.507119),
        (1.207021, -1.6015778, 2.5503619, 0.56745666), (1.0707227, -0.6211744, 0.53759336, 0.8713587),
        (1.0004961, -0.5007502, 0.37593752, 0.99900854))),
    1 / 16: (3.924558e-06, (
        (0.570107, -2.9273698, 7.50872, 0.503788), (1.0551378, -2.1613612, 4.242, 0.52637744),
        (1.1677033, -0.87097794, 0.9374952, 0.7233523), (1.0060785, -0.509253, 0.3866339, 0.9879196),
        (1.0000149, -0.500026, 0.37503207, 0.99997014))),
    1 / 8: (4.298987e-06, (
        (0.8083703, -2.6270123, 6.043878, 0.5095253), (1.2256233, -1.3933411, 2.025342, 0.5934865),
        (1.0446595, -0.57272905, 0.46997166, 0.91596806), (1.0001892, -0.5002882, 0.37535968, 0.9996216))),
    1 / 4: (3.913127e-06, (
        (1.0999079, -2.0420382, 3.8439553, 0.53271866), (1.1446761, -0.7967382, 0.81003237, 0.7570916),
        (1.0036212, -0.5054929, 0.38189024, 0.99277395), (1.0000095, -0.5000179, 0.3750219, 0.999981))),
}
# binary32 prefix chains (monomial c1, c3, c5; anchored top <= 1 with a 2^-20 guard): rho0 -> (rho_out, stages)
PREFIX_TABLE = {
    1e-3: (0.072706, ((4.2526693, -12.605926, 9.353137), (4.2402067, -12.501404, 9.261079),
                      (4.1871543, -12.062977, 8.875709))),
    1e-4: (0.086606, ((4.0535474, -10.914827, 7.348335), (4.2554193, -12.62907, 9.373531),
                      (4.2519164, -12.599594, 9.347558), (4.2370005, -12.4746065, 9.237488),
                      (4.17352, -11.951992, 8.77836))),
}


def rn_1_8_7(x):
    """Round-to-nearest-even binary32 -> (1,8,7) (bit trick; NaN preserved), returned as float32."""
    x32 = np.ascontiguousarray(x, dtype=F32)
    bits = x32.view(np.uint32)
    out = ((bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(F32)
    return np.where(np.isnan(x32), F32(np.nan), out)


def q8(X, b=128):
    """e4m3 (RNE, 3 fraction bits, max 448) with one power-of-two scale 2^ceil(log2(amax/448)) per b x b block."""
    X = np.asarray(X, dtype=np.float64)
    m, n = X.shape
    P = np.zeros((-(-m // b) * b, -(-n // b) * b))
    P[:m, :n] = X
    B = P.reshape(P.shape[0] // b, b, P.shape[1] // b, b)
    am = np.abs(B).max(axis=(1, 3), keepdims=True)
    s = np.ldexp(1.0, np.ceil(np.log2(np.where(am > 0, am, 1.0) / 448.0)).astype(int))
    a = np.abs(B / s)
    e = np.ldexp(1.0, (np.maximum(np.floor(np.log2(np.where(a > 0, a, 1.0))), -6) - 3).astype(int))
    return (np.copysign(np.round(a / e) * e, B) * s).reshape(P.shape)[:m, :n].astype(F32)


def tile_sram_bytes(bm=BLOCK_M, bn=BLOCK_N, bk=BLOCK_K):
    return 2 * (bm * bk + bk * bn) + 4 * bm * bn


assert tile_sram_bytes() <= SRAM_LIMIT


def mm(A, B, engine=True):
    """Tiled C = A B. engine=True: (1,8,7) operands, exact products, binary32 accumulator per (BM, BN) tile,
    K-tiles added into it in order. engine=False: binary64 reference with the same loop nest."""
    dt = F32 if engine else np.float64
    A = rn_1_8_7(A) if engine else np.asarray(A, dtype=dt)
    B = rn_1_8_7(B) if engine else np.asarray(B, dtype=dt)
    m, k = A.shape
    n = B.shape[1]
    C = np.empty((m, n), dtype=dt)
    for i0 in range(0, m, BLOCK_M):
        for j0 in range(0, n, BLOCK_N):
            acc = np.zeros((min(BLOCK_M, m - i0), min(BLOCK_N, n - j0)), dtype=dt)
            for k0 in range(0, k, BLOCK_K):
                acc += np.matmul(A[i0:i0 + BLOCK_M, k0:k0 + BLOCK_K], B[k0:k0 + BLOCK_K, j0:j0 + BLOCK_N], dtype=dt)
            C[i0:i0 + BLOCK_M, j0:j0 + BLOCK_N] = acc
    return C


def stage_sr(X, g0, g1, g2, c0, fp8=False):
    """One S_R stage in the engine (binary32 in/out); fp8: e4m3 X~ and M operands (THM-B11), exact in (1,8,7)."""
    q = q8 if fp8 else rn_1_8_7
    Xt = q(X)
    R = mm(Xt, Xt.T)
    R[np.diag_indices_from(R)] -= F32(c0)
    M = F32(g1) * R + F32(g2) * mm(R, R)
    return (F32(g0) * Xt + mm(q(M), Xt)).astype(F32)


def stage_b32(X, c1, c3, c5):
    """Noise-free monomial stage in binary32 (prefix for rho0 < RHO_ENGINE_MIN; no (1,8,7) rounding)."""
    X = np.asarray(X, dtype=F32)
    A = np.matmul(X, X.T, dtype=F32)
    M = F32(c3) * A + (F32(c5) * np.matmul(A, A, dtype=F32) if c5 != 0.0 else F32(0.0))
    return (F32(c1) * X + np.matmul(M, X, dtype=F32)).astype(F32)


def frobenius_upper(G):
    """Certified nu >= ||G||_F >= sigma_1 from binary32 work (row sums then total; gamma_(n+m+1) inflation)."""
    G32 = np.asarray(G, dtype=F32)
    m, n = G32.shape
    tot = float(np.sum(np.sum(G32 * G32, axis=1, dtype=F32), dtype=F32))
    gam = (n + m + 1) * U32 / (1.0 - (n + m + 1) * U32)
    return math.sqrt(tot * (1.0 + gam)) * (1.0 + 2.0 ** -20)


def power_lower(G, iters=4, seed=0):
    """l0 <= sigma_1 (Rayleigh quotient ||G^T v|| / ||v|| after a few binary32 power steps; deflated by 2^-10
    to cover binary32 rounding of the two products)."""
    G32 = np.asarray(G, dtype=F32)
    v = np.random.default_rng(seed).standard_normal(G32.shape[0]).astype(F32)
    for _ in range(iters):
        v = G32 @ (G32.T @ v)
        v /= F32(np.linalg.norm(v))
    return float(np.linalg.norm(G32.T @ v) / np.linalg.norm(v)) * (1.0 - 2.0 ** -10)


def safe_floor(m):
    """Rigorous engine floor: ||rn(X) - X||_2 <= u' ||X||_F <= u' sqrt(m) for ||X||_2 <= 1, so an engine stage cannot
    erase a singular value >= 2 u' sqrt(m) (hunter J5: rn(X0) can drop rank when kappa >~ 257/sqrt(m))."""
    return max(RHO_ENGINE_MIN, 2.0 * math.sqrt(m) / 257.0)


def select_chain(rho0, m=1, safe=True):
    """-> (prefix stages [(c1, c3, c5) monomial, run in binary32], engine stages, calibrated eps). The prefix lifts the
    design floor to >= safe_floor(m) (safe) or RHO_ENGINE_MIN (calibrated mode, generic inputs only)."""
    if not rho0 > 0.0:
        raise ValueError("rho0 must be > 0")
    floor = safe_floor(m) if safe else RHO_ENGINE_MIN
    pre, rho = [], float(rho0)
    if rho < floor:
        pk = [k for k in PREFIX_TABLE if k <= rho]
        if pk and rho < 1.0 / 16:
            rho, st = PREFIX_TABLE[max(pk)]
            pre += [tuple(c) for c in st]
        while rho < floor:                                   # closed-form optimal cubics (binary32, exact design)
            c1, c3, lo, top = cubic_stage(rho)
            g = (1.0 - 2.0 ** -20) / top                     # top anchored just below 1
            pre.append((c1 * g, c3 * g, 0.0))
            rho = lo * g
    key = max(k for k in SR_TABLE if k <= rho)
    return tuple(pre), SR_TABLE[key][1], SR_TABLE[key][0]


def polar_187(G, kappa=None, rho0=None, nu=None, safe=True):
    """Q ~ Polar(G) as binary32 (m x n, m <= n). Supply kappa >= sigma_1/sigma_min, or rho0 <= sigma_min/nu.
    safe=True: binary32 prefix until rho >= safe_floor(m) (correct for adversarial, tie-coherent inputs);
    safe=False: engine from rho >= 1/160 (calibrated omega = 0.5; generic inputs). Pre-scale max|G| ~ 1 (kill B1-K7; b16 does)."""
    G = np.asarray(G)
    if G.shape[0] > G.shape[1]:
        Q, info = polar_187(G.T, kappa, rho0, nu, safe)
        return Q.T, info
    nu = frobenius_upper(G) if nu is None else float(nu)
    if rho0 is None:
        if kappa is None:
            raise ValueError("need kappa or rho0")
        rho0 = power_lower(G) / (nu * float(kappa))      # sigma_min/nu >= (sigma_1/kappa)/nu >= l0/(kappa nu)
    pre, stages, eps = select_chain(rho0, G.shape[0], safe)
    X = (np.asarray(G, dtype=np.float64) / nu).astype(F32)
    for c in pre:
        X = stage_b32(X, *c)
    key = next(k for k, v in SR_TABLE.items() if v[1] is stages)
    fp8_ok = OPERAND_FMT == "fp8" and not FP8_ACC.startswith("tc_H100") and FP8_MIN_N <= G.shape[1] <= FP8_MAX_N
    f8 = FP8_STAGES[key] if fp8_ok else ()
    eps = max(eps, FP8_EPS[key]) if f8 else eps            # K4c: report the Lemma R8 value whenever fp8 stages run
    for t, s in enumerate(stages):
        X = stage_sr(X, *s, fp8=t in f8)
    if ACC_MODEL.endswith("_chain"):
        import b5_certified_spectral_brackets as B5          # lazy: b5 imports this module
        eps = max(eps, 0.5 * B5.gam(B5.h_acc(G.shape[1], ACC_MODEL)))
    return X, {"nu": nu, "rho0": rho0, "prefix_stages": len(pre), "engine_stages": len(stages), "fp8_stages": f8,
               "eps_model": eps, "rect_gemms": 2 * (len(pre) + len(stages)), "square_gemms": len(pre) + len(stages)}


def cubic_stage(rho):
    """Optimal odd cubic on [rho, 1] (closed form, Chen-Chow / Polar Express): p = beta (s x - x^3), next rho."""
    s = 1.0 + rho + rho * rho
    big, small = 2.0 * s ** 1.5 / (3.0 * math.sqrt(3.0)), rho * (1.0 + rho)
    beta = 2.0 / (big + small)
    return beta * s, -beta, beta * small, beta * big       # c1, c3, min on [rho,1], max on [0,1]


def polar_fp64(G, rho0, tol=1e-15, max_stages=80):
    """binary64 reference: greedy optimal cubics (closed form) with the same tiled loop nest; < 1e-12."""
    X = np.asarray(G, dtype=np.float64)
    nu = np.linalg.norm(X)                       # Frobenius >= sigma_1
    X = X / nu
    rho = float(rho0) * (1.0 - 1e-12)
    for _ in range(max_stages):
        c1, c3, lo, top = cubic_stage(rho)
        X = (c1 * X + c3 * mm(mm(X, X.T, engine=False), X, engine=False)) / top
        rho = lo / top
        if 1.0 - rho < tol:
            break
    return X
