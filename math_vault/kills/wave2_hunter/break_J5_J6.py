#!/usr/bin/env python3
"""BREAK J5 and J6 (B2 Gram-space accumulation).  Exit 0 == both statements broken (reproduced).
J5: 'binary32 m x m arithmetic + 2-slice Ozaki split of W_T in the final product (3 engine GEMMs:
     A_0 = mm(X_0,X_0^T), Q = mm(W_hi,X_0) + mm(W_lo,X_0)) gives ||QQ^T - I||_2 <= 0.05 for kappa(X_0) <= 2^10'.
J6: 'restarted Gram scheme, S segments (A = mm(X,X^T); W_s in binary32 Gram space; X <- mm(W_s, X)), equal
     per-segment gain kappa^(1/S): ||QQ^T - I||_2 <= 3 S u kappa^(1/S) + 0.01,  u = 2^-8'.
MECHANISM (chain-independent): every engine GEMM rounds its operand X_0 to (1,8,7).  Build X_0 = F + theta 1 s^T with
F = kron(H_m[:,1:], ones(1,L)) (+-1 entries, F^T 1 = 0, rank m-1, flat spectrum) and theta = 2^-9 (1 - 2^-12) < every
half-gap of +-1.  Then rn(X_0) = F EXACTLY (rank m-1) while kappa(X_0) = 1/(theta sqrt(m-1)) is SMALL
(512.1 for m=2; 22.65 for m=512).  Any product mm(., X_0) has rank <= m-1, so sigma_min(Q) ~ 0 and
||QQ^T - I||_2 >= 1 - O(u32) whatever the polynomial chain, basis, scaling or number of segments.
Minimal instance m = n = 2:  X_0 = [[1+t, 1-t], [-1+t, -1-t]],  t = theta,  sigma = {2, 2t}.
Part C (generic, J5 only): Gaussian singular vectors, spectrum {0.98 x 1 (m-1 times), 0.98/1024}, m=128, n=16384:
||QQ^T - I|| ~ 0.28 (A_0's binary32 accumulation error ~ sqrt(n) u32 kappa^2 swamps lambda_min)."""
import os, sys, warnings, time
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, "/workspace/claude-work/verify")
from float_formats import rn_1_8_7, matmul_1_8_7_acc32 as mm, ozaki_split_2_1_8_7
import b2_gram as bg

U = 2.0 ** -8
THETA = 2.0 ** -9 * (1 - 2.0 ** -12)


def sylvester(m):
    H = np.ones((1, 1))
    while H.shape[0] < m:
        H = np.block([[H, H], [H, -H]])
    return H


def collapse_input(m, L, rng):
    H = sylvester(m)
    F = np.kron(H[:, 1:], np.ones((1, L)))                       # m x (m-1)L, entries +-1, F^T 1 = 0
    n = F.shape[1]
    h = np.tile(np.r_[np.ones(L // 2), -np.ones(L // 2)], m - 1)  # balanced inside every L-chunk -> F s = 0
    X0 = F + THETA * np.outer(np.ones(m), h)
    return X0, F


def chain_for(kap, eps=1e-3):
    T, ch, rh, E = bg.stages_needed(1.0 / kap, eps, 5)
    return ch


def j5_pipeline(X0, chain):
    A0 = mm(X0, X0.T)
    W = bg.gram_R2(A0, chain, "F")
    if W is None:
        return np.inf, None
    hi, lo = ozaki_split_2_1_8_7(W)
    Q = (mm(hi, X0) + mm(lo, X0)).astype(np.float64)
    return float(np.linalg.norm(Q @ Q.T - np.eye(len(Q)), 2)), Q


def seg_chain(rho, target, last):
    T = 1
    while True:
        ch, rh, E = bg.greedy_chain(rho, [5] * T)
        if rh[-1] >= target or T > 30:
            return ch, E
        T += 1


def j6_pipeline(X0, kap, S):
    g = kap ** (1.0 / S)
    X = np.asarray(X0, dtype=np.float32)
    for s in range(S):
        rho = 1.0 / (kap ** ((S - s) / S)) / 1.05 / (1.02 if s > 0 else 1.0)  # margins
        last = s == S - 1
        ch, E = seg_chain(rho, 1 - 2e-3 if last else min(1.0, g * rho * 1.05), last)
        A = mm(X, X.T)
        W = bg.gram_R2(A, ch, "F")
        if W is None:
            return np.inf
        X = mm(W, X)
        if not last:
            X = (X / np.float32((1 + E) * 1.02)).astype(np.float32)   # 2% safety margin at the top end
    Q = X.astype(np.float64)
    return float(np.linalg.norm(Q @ Q.T - np.eye(len(Q)), 2))


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    broken5 = broken6 = True
    for (m, L) in [(2, 1), (64, 4), (512, 2)]:
        if m == 2:
            X0 = np.array([[1 + THETA, 1 - THETA], [-1 + THETA, -1 - THETA]]); F = np.array([[1., 1.], [-1., -1.]])
        else:
            X0, F = collapse_input(m, L, rng)
        assert np.array_equal(rn_1_8_7(X0).astype(np.float64), F), "rn(X0) != F"
        sc = 1.0 / np.linalg.svd(F, compute_uv=False)[0]  # exact power of two: sigma_max(X0) = sigma_max(F) = 1 after scaling
        sc = 2.0 ** np.round(np.log2(sc)); assert abs(sc * np.linalg.svd(F, compute_uv=False)[0] - 1) < 1e-12
        X0, F = X0 * sc, F * sc
        assert np.array_equal(rn_1_8_7(X0).astype(np.float64), F)
        s = np.linalg.svd(X0, compute_uv=False)
        kap = s[0] / s[-1]
        rF = np.linalg.matrix_rank(F)
        e5, Q = j5_pipeline(X0, chain_for(2.0 ** 10 * 1.05))
        sq = np.linalg.svd(Q, compute_uv=False) if Q is not None else [np.nan]
        print(f"[J5] m={m} n={X0.shape[1]} kappa(X0)={kap:.3f} (<=2^10) rank(rn X0)={rF} (<m)  "
              f"||QQ^T-I||={e5:.4f} (claim <= 0.05)  sigma_max(X0)={s[0]:.4f} sigma_min(Q)={sq[-1]:.2e}")
        broken5 &= (kap <= 2 ** 10) and e5 > 0.05
        for S in range(1, 7):
            e6 = j6_pipeline(X0, kap, S)
            bnd = 3 * S * U * kap ** (1.0 / S) + 0.01
            flag = e6 > bnd
            print(f"   [J6] S={S} err={e6:.4f} bound={bnd:.4f} {'VIOLATED' if flag else 'ok'}")
            if m == 512:
                broken6 &= flag
            if m == 2 and S >= 2:
                broken6 &= flag
    # Part C: generic input, J5
    m, n = 128, 16384
    sig = 0.98 * np.r_[np.ones(m - 1), 1.0 / 2 ** 10]
    Uo = np.linalg.qr(rng.standard_normal((m, m)))[0]; Vo = np.linalg.qr(rng.standard_normal((n, m)))[0]
    X0 = (Uo * sig) @ Vo.T
    e5, _ = j5_pipeline(X0, chain_for(2.0 ** 10 * 1.05 / 0.98))
    print(f"[J5 generic] m={m} n={n} kappa=1024 spectrum 'one': ||QQ^T-I||={e5:.4f}")
    broken5 &= e5 > 0.05
    print(f"J5 broken: {broken5}   J6 broken: {broken6}   ({time.time() - t0:.1f}s)")
    return 0 if (broken5 and broken6) else 1


if __name__ == "__main__":
    sys.exit(main())
