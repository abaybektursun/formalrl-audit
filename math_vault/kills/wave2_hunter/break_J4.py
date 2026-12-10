#!/usr/bin/env python3
"""BREAK J4: 'a binary32 Cholesky of A_0 - s I that completes without a negative pivot certifies
lambda_min(A_0) >= s/2 whenever s >= 10 m u32 tr(A_0)'  (u32 = 2^-24; naive Rump test without underflow term).
Exit 0 == broken under BOTH readings of A_0 (reproduced).
Part 1 (A_0 = the stored binary32 matrix; gradual underflow):  t = 2^-149, m = 6,
    A_0 = t (6 I - J) (PSD, A_0 1 = 0 so lambda_min = 0),  s = t >= 10*6*2^-24*tr = 1.07e-4 t.
    A_0 - sI = t(5I - J): pivots 4t; r_1j = -t/sqrt(4t) = -2^-75.5; r_1j^2 = 2^-151 < 2^-150 rounds to ZERO,
    so every Schur update is lost and all pivots stay 4t > 0 -> 'certified' lambda_min >= t/2, truth 0.
    (Rump's isspd adds an underflow term ~ m^2 eta that this naive test omits; needs m >= 6 here.)
Part 2 (A_0 = G G^T, Cholesky on the engine Gram mm(G, G^T)):  G = [[a, 1], [c a, c]] with a = 129/128,
    c = 1 + 4065*2^-20 (row 2 = c * row 1 EXACTLY -> rank 1, lambda_min(GG^T) = 0).  rn(c a) rounds UP,
    rn(c) rounds DOWN, so rn(G) has det -2^-7 and the engine Gram has lambda_min ~ 1.5e-5 > s = 4.8e-6.
Part 3 (stored reading, normal range): fuzz on near-threshold spectra -> SURVIVES (min lambda_min/s on success printed)."""
import os, sys, time
import numpy as np
sys.path.insert(0, "/workspace/claude-work/verify")
from float_formats import rn_1_8_7, matmul_1_8_7_acc32 as mm

f32 = np.float32
U32 = 2.0 ** -24


def chol32_scalar(A):
    """Right-looking-free, dot-product (Cholesky-Crout) form, all scalar binary32 ops, recursive sums."""
    m = A.shape[0]
    A = A.astype(f32)
    R = np.zeros((m, m), dtype=f32)
    for j in range(m):
        acc = A[j, j]
        for k in range(j):
            acc = f32(acc - f32(R[k, j] * R[k, j]))
        if not (acc > 0):
            return None, j, acc
        R[j, j] = f32(np.sqrt(acc))
        for i in range(j + 1, m):
            acc2 = A[j, i]
            for k in range(j):
                acc2 = f32(acc2 - f32(R[k, j] * R[k, i]))
            R[j, i] = f32(acc2 / R[j, j])
    return R, m, None


def certify(A32):
    m = A32.shape[0]
    tr = float(np.sum(np.diag(A32).astype(np.float64)))
    return tr


def main():
    t0 = time.time()
    broken = True
    # -------- Part 1
    t = np.float32(2.0 ** -149)
    m = 6
    A0 = (np.eye(m) * 6 - np.ones((m, m))).astype(f32) * t           # exact subnormal multiples of 2^-149
    tr = float(np.sum(np.diag(A0).astype(np.float64)))
    s = float(t)
    assert s >= 10 * m * U32 * tr
    lam_min = 0.0 if np.all(A0.astype(np.float64).sum(1) == 0) else np.nan   # A_0 @ ones == 0 exactly, A_0 PSD
    As = (A0 - np.float32(s) * np.eye(m, dtype=f32)).astype(f32)
    R, j, piv = chol32_scalar(As)
    ok1 = R is not None and lam_min < s / 2
    print(f"Part 1: m={m}, A_0 = 2^-149 (6I - J), s = 2^-149 (>= 10 m u32 tr = {10 * m * U32 * tr:.3e})")
    print(f"   Cholesky completed: {R is not None};  pivots^2 = {[float(R[i, i]) ** 2 for i in range(m)] if R is not None else piv}")
    print(f"   certified lambda_min >= s/2 = {s / 2:.3e};  true lambda_min(A_0) = {lam_min:.3e} (A_0 @ ones = {A0.astype(np.float64).sum(1).tolist()})")
    print(f"   -> J4 (stored reading) BROKEN: {ok1}")
    broken &= ok1
    # -------- Part 2
    a = 129.0 / 128.0
    c = 1.0 + 4065 * 2.0 ** -20                                      # just below 1 + 2^-8
    G = np.array([[a, 1.0], [c * a, c * 1.0]])
    assert G[1, 0] == c * a and G[1, 1] == c                          # exact in binary64 -> rank(G) = 1 exactly
    from fractions import Fraction as Fr
    Gx = [[Fr(x) for x in row] for row in G]
    detG = Gx[0][0] * Gx[1][1] - Gx[0][1] * Gx[1][0]
    A0 = mm(G, G.T)
    m = 2
    tr = float(np.trace(A0.astype(np.float64)))
    s = 10 * m * U32 * tr
    R, j, piv = chol32_scalar((A0 - np.float32(s) * np.eye(m, dtype=f32)).astype(f32))
    lam_eng = np.linalg.eigvalsh(A0.astype(np.float64))[0]
    print(f"Part 2: G = {G.tolist()}  exact det(G) = {detG}  -> lambda_min(G G^T) = 0 exactly")
    print(f"   rn(G) = {rn_1_8_7(G).tolist()};  engine Gram lambda_min = {lam_eng:.3e};  s = 10 m u32 tr = {s:.3e}")
    ok2 = R is not None and detG == 0
    print(f"   Cholesky of mm(G,G^T) - sI completed: {R is not None} -> certifies lambda_min(GG^T) >= {s / 2:.3e}; truth 0."
          f"  J4 (Gram reading) BROKEN: {ok2}")
    broken &= ok2
    # -------- Part 3: fuzz in the normal range (stored reading) -- expected to survive
    rng = np.random.default_rng(0)
    worst = np.inf
    nsucc = 0
    for trial in range(400):
        m = int(rng.integers(2, 13))
        Q = np.linalg.qr(rng.standard_normal((m, m)))[0]
        lam = np.exp(rng.uniform(-3, 0, m)); lam[0] = 0
        A = ((Q * lam) @ Q.T).astype(f32)
        A = ((A + A.T) / 2).astype(f32)
        tr = float(np.trace(A.astype(np.float64)))
        lmin = np.linalg.eigvalsh(A.astype(np.float64))[0]
        s = 10 * m * U32 * tr
        shift = rng.uniform(-1.0, 1.5) * s                               # place lambda_min around the threshold
        A2 = (A + f32(shift) * np.eye(m, dtype=f32)).astype(f32)
        lmin2 = np.linalg.eigvalsh(A2.astype(np.float64))[0]
        tr2 = float(np.trace(A2.astype(np.float64))); s2 = 10 * m * U32 * tr2
        R, _, _ = chol32_scalar((A2 - f32(s2) * np.eye(m, dtype=f32)).astype(f32))
        if R is not None:
            nsucc += 1
            worst = min(worst, lmin2 / s2)
    print(f"Part 3 (normal range fuzz, 400 trials, {nsucc} successes): min lambda_min/s over successes = {worst:.4f} (>= 0.5 survives)")
    print(f"J4 broken: {broken}  ({time.time() - t0:.1f}s)")
    return 0 if broken else 1


if __name__ == "__main__":
    sys.exit(main())
