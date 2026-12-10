"""Certified spectral-norm bracket l0 <= sigma_1(G) <= nu_hat for polar pre-scaling (THM-B5).

Drop-in. Upper bound (deterministic, never undershoots under the stated rounding model): Schatten-2p ladder
    C_0 = G~ G~^T (engine),  B_j = 2^-k_j C_j (exact power-of-two rescale),  C_{j+1} = rn(B_j) rn(B_j) (engine),
    nu = ||B_J||_F^(1/2^(J+1)) (rescaled)  -> S_2p(G), p = 2^(J+1), with sigma_1 <= S_2p <= m^(1/2p) sigma_1,
inflated by the rigorous per-level terms of THM-B5 Theorem L: operand rounding d_j = ||B_j - rn(B_j)||_2 (exact
difference, bounded by min(Frobenius, Collatz-Wielandt)), accumulation a_j = gamma_h rho(|rn B_j|)^2, Frobenius
sum gamma_(2m-1), and the input rounding of G. Scalars run in binary64 with outward (nextafter) rounding;
Collatz-Wielandt bounds use O(m^2) / O(mn) binary64 matvecs (no factorisation).
A naive (un-inflated) ladder DOES undershoot: G = 1_{257x257} gives 257 (256/257)^(1-2^-J) (kill B5-K1), which
is inside the window where noise-free quintic chains diverge (THM-B1, kill B1-K3).
Lower bound (deterministic; binary64 matvecs, deflated by 1e-10 for their rounding): k power steps on A = G G^T,
l0 = sqrt(max_t ||A y_t||) with ||y_t|| = 1 (each ratio <= lambda_1; THM-B5 Thm 2.3 gives the probability that
it is within eps^(-1/2k) of sigma_1 for the moment form).

    nu_hat = certified_nu(G)                 # J = 3 (Schatten-16 in sigma: p = 16): cost-optimal for m in [173, 30000]
    l0, nu_hat = bracket(G)                  # F_cert = nu_hat / l0 <= m^(1/32) (1 + inflation) for J = 3
    Q, info = polar_187(G, kappa, nu=nu_hat) # impl/b1_noise_penalised_minimax_chains.py

Guards (copy-paste): J_DEFAULT = 3; the tiled engine GEMM accumulates K in tiles of BLOCK_K = 128, so every entry is a
summation tree of height h = 127 + ceil(K/128) - 1 (bounded height is REQUIRED for N >= 8192: with an arbitrary
tree, h = n - 1 and the Gram term floors the certificate at 1.15 / 1.49 / 2.39 for N = 8192 / 16384 / 32768).
Tensor cores (THM-B9): certified_nu(G, acc="tc_A100" | "tc_H100" | "tc_V100" | "tc_B200") with promoted K-tiles (fresh MMA
fragment per BLOCK_K tile + one RN fp32 add): h = DELTA ceil(min(K,128)/N_FMA) + ceil(K/128) - 1 (A100: 144 + T - 1).
Cost at J = 3: 2m^2 n + 6m^3 FLOPs (0.78 of one quintic stage at n = 4m); wire 3m(m+1) scalars (Gram only, P = 4).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b1_noise_penalised_minimax_chains import BLOCK_K, mm, q8, rn_1_8_7  # noqa: E402

U32, U64, ETA32 = 2.0 ** -24, 2.0 ** -53, 2.0 ** -150
ACC_U = U32                      # unit of every gamma below; platform effects enter through the index h_acc (THM-B9)
J_DEFAULT = 3
# Accumulator model (THM-B9). "rn": binary32 round-to-nearest, tiled tree (the simulated engine, THM-B5 (A1)).
# "tc_<ARCH>": truncating tensor-core block FMA (Khattak-Mikaitis 2025), each BLOCK_K K-tile accumulated from 0 in
# a fresh fragment, then ONE round-to-nearest binary32 add into the master accumulator (= the mm loop nest; DeepGEMM-
# style promotion).  "tc_<ARCH>_chain": the whole K chained through the MMA accumulator (plain cuBLAS, tl.dot(a, b, acc)):
# valid, but h ~ 0.6..2.5 K floors the certificate at N >= 8192 -- use promotion.  ACC_MODEL MUST describe the GEMM
# that really runs: "rn" on tensor cores undershoots (kill B9-K1, -2.3e-4), and "tc_<ARCH>" on a kernel that does not
# promote per BLOCK_K undershoots too (-8e-5); when unsure use "tc_<ARCH>_chain" (valid for both).
ACC_MODEL = "tc_A100_chain"       # SAFE DEFAULT: dominates rn, the promoted models and the A100/H100/B200 bf16 chains for
# every K (a partial H100 block of k <= 8 products costs <= 5.5 u < 9 u, tc-model refinement); V100 fp16: "tc_V100_chain".
# (A100/H100/B200; h_A100_chain(K) = 9 ceil(K/8) >= tree_height(K) for all K).  Tighten explicitly: "rn" for the
# simulated / CPU engine, "tc_H100" (== rn for K >= 20) or "tc_A100" for promoted tensor-core kernels (THM-B9).
# arch -> (N_FMA products per block, neab extra alignment bits, DELTA = proven per-block error / 2^-24), bf16 -> fp32
# (verify/tc_formats.py, bit-accurate vs published GPU vectors; A100 = A2/A30/L40S, H100 = H200/B200).
TC_ARCH = {"V100": (4, 0, 8.0), "A100": (8, 1, 9.0), "H100": (16, 2, 9.5), "B200": (16, 2, 9.5)}
TC_ARCH_FP8 = {"H100fp8": (32, -10, 67584.0), "B200fp8": (32, 2, 17.5)}  # e4m3 (THM-B11): Delta = (N+1) 2^-F at F = 13
ETA_TC = 2.0 ** -126             # per-product underflow loss bound if subnormal products are flushed (FTZ-safe)


def _up(x):
    return float(np.nextafter(float(x), math.inf))


def _dn(x):
    return float(np.nextafter(float(x), -math.inf))


def gam(k, u=None):
    u = ACC_U if u is None else u
    return _up(k * u / (1.0 - k * u))


def tree_height(K):
    """Height of the summation tree of the tiled engine GEMM (impl/b1 mm): in-tile + sequential tile adds."""
    return min(K, BLOCK_K) - 1 + (-(-K // BLOCK_K) - 1)


def h_acc(K, model=None):
    """Index h with |mm(a, b) - a.b| <= gam(h) |a|.|b| + K eta for a length-K engine dot product (THM-B9 Lemma T):
    a run of L products chained from 0 costs DELTA ceil(L/N); promoted K-tiles add ceil(K/BLOCK_K) - 1 RN tile adds."""
    model = ACC_MODEL if model is None else model
    if model == "rn":
        return tree_height(K)
    N, _, delta = {**TC_ARCH, **TC_ARCH_FP8}[model.split("_")[1]]
    run = lambda L: delta * -(-L // N)
    if model.endswith("_chain"):
        return run(K)
    return run(min(K, BLOCK_K)) + (-(-K // BLOCK_K) - 1)


def eta_acc(model=None):
    return ETA32 if (ACC_MODEL if model is None else model) == "rn" else ETA_TC


def fro_up(X):
    X = np.asarray(X, dtype=np.float64)
    N = X.size + 1
    return _up(math.sqrt(_up(float(np.sum(X * X)) / _dn(1.0 - N * U64 / (1 - N * U64)))))


def cw_bound(apply, size, dims, iters=8):
    """Collatz-Wielandt: rho(W) <= max_i (W x)_i / x_i for entrywise-nonnegative W (any x > 0)."""
    corr = 1.0
    for d in dims:
        corr /= _dn(1.0 - (d + 2) * U64 / (1 - (d + 2) * U64))
    x, best = np.ones(size), math.inf
    for _ in range(iters):
        y = apply(x)
        best = min(best, _up(_up(float(np.max(y / x)) * (1 + 2 * U64)) * corr))
        mx = float(np.max(y))
        if mx <= 0.0:
            return 0.0
        x = np.maximum(y / mx, 2.0 ** -40)
    return best


def _sym_spec_ub(D):
    A = np.abs(D)
    return min(fro_up(D), cw_bound(lambda x: A @ x, D.shape[0], (D.shape[0],)))


def _rect_spec_ub(D):
    A = np.abs(D)
    c = 1.0 / _dn(1.0 - (max(A.shape) + 2) * U64 * 1.01)
    return min(fro_up(D), _up(math.sqrt(_up(float(A.sum(0).max()) * c) * _up(float(A.sum(1).max()) * c))))


def _mirror(C):
    return (np.triu(C) + np.triu(C, 1).T).astype(C.dtype)


def certified_nu(G, J=J_DEFAULT, return_info=False, acc=None, engine=None, operand="bf16"):
    """nu_hat >= sigma_1(G) (THM-B5 Theorem L, engine mode E; THM-B9 for acc = "tc_*"). G is m x n (any orientation;
    uses the short side). acc: accumulator model (default ACC_MODEL); engine: the GEMM actually run (default mm).
    operand="fp8": e4m3 operands (q8; d_j stay exact differences) with acc="tc_B200fp8"/"tc_H100fp8" (THM-B11):
    valid, but looser by ~ omega u8 ||G||_F / sigma_1 -- not recommended (B11 Prop N)."""
    mmf = mm if engine is None else engine
    rn_1_8_7 = q8 if operand == "fp8" else globals()["rn_1_8_7"]   # noqa: N806  (operand lattice)
    G = np.asarray(G, dtype=np.float32)
    if G.shape[0] > G.shape[1]:
        G = G.T
    m, n = G.shape
    f64 = float(np.sqrt(np.sum(G.astype(np.float64) ** 2)))
    if f64 == 0.0:
        return (0.0, {}) if return_info else 0.0
    kG = int(np.frexp(f64)[1])                                   # 2^-kG ||G||_F in [1/2, 1)
    Gs = np.ldexp(G.astype(np.float64), -kG)
    Gt = rn_1_8_7(Gs.astype(np.float32))
    DG = Gs - Gt.astype(np.float64)
    dG = _rect_spec_ub(DG) if np.any(DG) else 0.0
    absG = np.abs(Gt.astype(np.float64))
    eG = _up(gam(h_acc(n, acc)) * cw_bound(lambda x: absG @ (absG.T @ x), m, (m, n)) + 2 * m * n * eta_acc(acc))
    C = _mirror(mmf(Gt, Gt.T))
    ks, a_t, d_t = [], [], []
    for j in range(J + 1):
        fC = float(np.sqrt(np.sum(C.astype(np.float64) ** 2)))
        k = min(int(np.frexp(fC)[1]), 0) if fC > 0 else 0       # scale UP only: exact, no overflow/underflow drift
        B = np.ldexp(C, -k).astype(np.float32)
        ks.append(k)
        if j == J:
            break
        Bt = rn_1_8_7(B)
        D = B.astype(np.float64) - Bt.astype(np.float64)
        d_t.append(_sym_spec_ub(D) if np.any(D) else 0.0)
        aB = np.abs(Bt.astype(np.float64))
        rho = cw_bound(lambda x: aB @ x, m, (m,))
        a_t.append(_up(gam(h_acc(m, acc)) * rho * rho * (1 + 4 * U64) + 2 * m * m * eta_acc(acc)))
        C = _mirror(mmf(Bt, Bt))
    S32 = float(np.sum(np.sum((B * B).astype(np.float32), axis=1, dtype=np.float32), dtype=np.float32))
    phi = _up(math.sqrt(_up(S32 / _dn(1.0 - gam(2 * m)))))      # >= ||B_J||_F >= ||B_J||_2
    for j in range(J - 1, -1, -1):
        phi = _up(_up(math.sqrt(_up(phi * 2.0 ** ks[j + 1] + a_t[j]))) + d_t[j])
    lam = _up(phi * 2.0 ** ks[0] + eG)                           # >= sigma_1(G~)^2
    nu_hat = 2.0 ** kG * _up(_up(math.sqrt(lam)) + dG)
    if return_info:
        return nu_hat, {"J": J, "p_sigma": 2 ** (J + 2), "worst_overshoot": m ** (1.0 / 2 ** (J + 2)),
                        "flops": 2 * m * m * n + 2 * J * m ** 3, "wire_P4": 3 * m * (m + 1)}
    return nu_hat


def moment_lower(G, k=8, seed=0):
    """l0 <= sigma_1 (deterministic): power steps y <- A y / ||A y||, A = G G^T, in binary64; every ratio
    ||A y|| (||y|| = 1) is <= lambda_1, so l0 = sqrt(max_t ||A y_t||), deflated by 1e-10 for binary64 rounding."""
    G = np.asarray(G, dtype=np.float64)
    if G.shape[0] > G.shape[1]:
        G = G.T
    y = np.random.default_rng(seed).standard_normal(G.shape[0])
    y /= np.linalg.norm(y)
    best = 0.0
    for _ in range(k):
        z = G @ (G.T @ y)
        nz = float(np.linalg.norm(z))
        if nz == 0.0:
            break
        best = max(best, nz)
        y = z / nz
    return math.sqrt(best) * (1.0 - 1e-10)


def bracket(G, J=J_DEFAULT, k=8):
    """(l0, nu_hat) with l0 <= sigma_1(G) <= nu_hat."""
    return moment_lower(G, k), certified_nu(G, J)
