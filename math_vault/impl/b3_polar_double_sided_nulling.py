"""Polar factor under double-sided nulling: Q = Polar(P_U G P_V), P_U = I - U_k U_k^T, P_V = I - V_k V_k^T (THM-B3).

Drop-in. Uses Polar(P_U G P_V) = U_perp Polar(H) V_perp^T with H = U_perp^T G V_perp (THM-B3 T1) in FULLY REDUCED
coordinates (THM-B3 FP1):
  1. H = U_perp^T G V_perp via k Householder reflectors on each side (binary32, 4kmn + 4(m-k)kn flops; the
     bases U_perp, V_perp are never formed);
  2. X = polar chain on the (m-k) x (n-k) matrix H in the (1,8,7) engine (impl/b1_noise_penalised_minimax_chains.py);
  3. Q = U_perp X V_perp^T by the same reflectors (same cost).
Why not ambient or left-reduced coordinates (measured, THM-B3 FP2 / Gate 4 note): in ambient coordinates the k
structural zeros are a repelling fixed point (rate p'(0) = c1 in [1.5, 4.1]; 3e-3 -> 1.2e-1 in 6 stages, kill
B3-K7). In left-reduced coordinates every engine operand rounding rn(X) tilts the rows into range(V_k) by O(u): the
leak reaches ~1e-2 after 7 stages and projecting it out costs O(leak^2) ~ 7e-5 in orthogonality. Fully reduced, both
constraints hold to binary32 lift accuracy (~2e-7) and the m-k active singular values inherit the THM-B1 orthogonality.
FLOPs: the reduction/lift is 16kmn - 8k^2 n in total; the chain runs on (m-k) x (n-k) (THM-B3 T8: within 0.1 % of
the left-reduced argmin, below the two-pass ambient baseline at every N in 1024..32768, k in {4, 16, 64}).

    Q, info = nulled_polar_187(G, U_k, V_k, kappa=100.0)   # kappa >= sigma_1(H)/sigma_min(H)
    Q = nulled_polar_fp64(G, U_k, V_k, rho0)               # binary64 reference, < 1e-11
Design input: sigma_min(H) >= sigma_m(G) * sqrt(1 - ||Polar(G) V_k||_2^2) (THM-B3 T2(6)); any nu >= ||G||_2 is valid for H.
U_k (m x k) and V_k (n x k) must have orthonormal columns (re-orthonormalise in binary32 if they come from a tracker).
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b1_noise_penalised_minimax_chains as B1  # noqa: E402

F32 = np.float32


def householder_basis(Uk, dtype=F32):
    """Reflectors H_j = I - tau_j v_j v_j^T with H_1 ... H_k [I_k; 0] = U_k D (D = diag(+-1)); returns (V, tau).
    Then U_perp := H_1 ... H_k [0; I_{m-k}] is an orthonormal basis of range(U_k)^perp."""
    A = np.array(Uk, dtype=dtype, copy=True)
    m, k = A.shape
    V = np.zeros((m, k), dtype=dtype)
    tau = np.zeros(k, dtype=dtype)
    for j in range(k):
        x = A[j:, j]
        alpha = -np.sign(x[0] if x[0] != 0 else 1.0) * np.linalg.norm(x)
        v = x.copy()
        v[0] -= alpha
        vn2 = float(v @ v)
        tau[j] = 2.0 / vn2 if vn2 > 0 else 0.0
        V[j:, j] = v
        A[j:, j:] -= tau[j] * np.outer(v, v @ A[j:, j:])
    return V, tau


def apply_qt(V, tau, M):
    """H_k ... H_1 M  (= [U_k D, U_perp]^T M), 4km cols flops."""
    M = np.array(M, dtype=V.dtype, copy=True)
    for j in range(V.shape[1]):
        v = V[j:, j]
        M[j:] -= tau[j] * np.outer(v, v @ M[j:])
    return M


def apply_q(V, tau, M):
    """H_1 ... H_k M."""
    M = np.array(M, dtype=V.dtype, copy=True)
    for j in reversed(range(V.shape[1])):
        v = V[j:, j]
        M[j:] -= tau[j] * np.outer(v, v @ M[j:])
    return M


def _reduce(G, Uk, Vk, dtype):
    Vu, tu = householder_basis(Uk, dtype)
    Vv, tv = householder_basis(Vk, dtype)
    k = Uk.shape[1]
    Y = apply_qt(Vu, tu, np.asarray(G, dtype=dtype))[k:]                  # U_perp^T G, (m-k) x n
    H = apply_qt(Vv, tv, Y.T)[k:].T                                       # U_perp^T G V_perp, (m-k) x (n-k)
    return H, (Vu, tu, Vv, tv)


def _lift(X, refl, k):
    Vu, tu, Vv, tv = refl
    p_, q_ = X.shape
    Z = np.zeros((q_ + k, p_), dtype=Vu.dtype)
    Z[k:] = X.T
    XV = apply_q(Vv, tv, Z).T                                             # X V_perp^T, (m-k) x n
    full = np.zeros((p_ + k, XV.shape[1]), dtype=Vu.dtype)
    full[k:] = XV
    return apply_q(Vu, tu, full)                                          # U_perp X V_perp^T


def nulled_polar_187(G, Uk, Vk, kappa=None, rho0=None, nu=None):
    """Polar(P_U G P_V) as binary32; the chain runs in the (1,8,7) engine on the (m-k) x n reduced matrix."""
    G = np.asarray(G)
    m, n = G.shape
    k = Uk.shape[1]
    assert m <= n and 0 < k < m and Vk.shape == (n, k)
    H, refl = _reduce(G, Uk, Vk, F32)
    X, info = B1.polar_187(H, kappa=kappa, rho0=rho0, nu=nu)
    Q = _lift(X.astype(F32), refl, k)
    info.update({"k": k, "reduce_lift_flops": 16 * k * m * n - 8 * k * k * n})
    return Q.astype(F32), info


def nulled_polar_fp64(G, Uk, Vk, rho0):
    """binary64 reference with the same reduction; rho0 <= sigma_min(H)/||H||_F."""
    H, refl = _reduce(G, Uk, Vk, np.float64)
    return _lift(B1.polar_fp64(H, rho0), refl, Uk.shape[1])
