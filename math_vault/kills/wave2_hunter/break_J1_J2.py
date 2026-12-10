#!/usr/bin/env python3
"""BREAK J1 and J2 (B5 Schatten ladder in the engine).  Exit 0 == both broken (reproduced).
Ladder: A_0 = mm(G,G^T), A_{j+1} = mm(A_j,A_j), nu_j = ||A_j||_F^(1/2^(j+1))  (p = 2^(j+2)), mm = matmul_1_8_7_acc32.
J1: nu_j >= sigma_1(G) for j <= 4, m <= 512.
J2: nu_j * (1 + 2^(j+1) u)^(1/2^(j+1)) >= sigma_1(G)  (u = 2^-8), ~ "(1+u)^(1/2) per level".
Mechanism: mm rounds G itself to (1,8,7).  If every entry sits just below its rounding midpoint, rn(G) = F loses
up to 2^-8 relative mass COHERENTLY along the top singular pair; with a J + c H structure (F_ij in {P, -N} on a
Hadamard sign pattern, J-direction dominant) the loss is  ~ 2^-8 * avg|F_ij| / a  = 2^-8 * t,  t = c/a up to
~sqrt(m), i.e. sigma_1(rn G) < sigma_1(G) / (1 + 2^-8 t).  Any level-independent relative inflation O(u) fails;
the correct certified correction is ADDITIVE: sigma_1(G) <= sigma_1(rn G) + (1/257) || |G| ||_2 <= ... + ||G||_F/257.
Part A (exact, j = 0..4): G = (1 + 2^-8 - 2^-18) * ones(2,2): rn(G) = ones, nu_j = 2 for all j, sigma_1(G) = 2(1+2^-8-2^-18).
   ratio^2 = 1 + 2^-7 + 2^-17 - 2^-25 + 2^-36 > 1 + 2^-7   -> J2 fails at j = 0 (and at every j; J1 fails everywhere).
Part B (m = 511, n = 1024): F_ij in {1, -N}, N = 117/128, G = F + 0.999 * (upward half gap):
   sigma_1(G)/nu_j ~ 1.036 at j = 3,4 (J2's inflation is <= 1.0098 under either reading)."""
import os, sys, warnings, time
from fractions import Fraction as Fr
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, "/workspace/claude-work/verify")
from float_formats import rn_1_8_7, matmul_1_8_7_acc32 as mm

U = 2.0 ** -8


def sylvester(m):
    H = np.ones((1, 1))
    while H.shape[0] < m:
        H = np.block([[H, H], [H, -H]])
    return H


def ladder(G, J=4):
    A = mm(G, G.T)
    out = []
    for j in range(J + 1):
        out.append(np.linalg.norm(A.astype(np.float64)) ** (1.0 / 2 ** (j + 1)))
        A = mm(A, A)
    return np.array(out)


def infl(j):
    return (1 + 2 ** (j + 1) * U) ** (1.0 / 2 ** (j + 1))


def main():
    t0 = time.time()
    ok1 = ok2 = True
    # ---------------- Part A: exact 2x2 rank-1
    g = 1 + 2.0 ** -8 - 2.0 ** -18
    G = np.full((2, 2), g)
    assert np.array_equal(rn_1_8_7(G), np.ones((2, 2), np.float32))
    nu = ladder(G)
    s1 = 2 * g
    print("Part A  G = (1+2^-8-2^-18)*ones(2,2): sigma_1 =", repr(s1), " nu_j =", nu.tolist())
    A_viol = []
    for j in range(5):
        assert nu[j] == 2.0                                     # exact: all sums are small integers
        # exact check of sigma_1 > nu_j * infl(j):  (g)^(2^(j+1)) > 1 + 2^(j+1) u
        lhs = Fr(g) ** (2 ** (j + 1)); rhs = 1 + Fr(2 ** (j + 1)) * Fr(1, 256)
        A_viol.append(lhs > rhs)
        print(f"   j={j}: sigma_1/nu = {s1 / nu[j]:.9f}   J2 inflation = {infl(j):.9f}   exact violation of J2: {lhs > rhs}")
    ok1 &= all(s1 > nu[j] for j in range(5))
    ok2 &= A_viol[0]
    # ---------------- Part B: J + cH, m = 511, one N per level (larger t needs larger p to hide sigma_2..)
    m, L = 511, 2
    H = sylvester(m + 1)[1:m + 1]
    Xp = np.kron(H, np.ones((1, L)))
    best = {}
    for N in (94.0 / 128, 111.0 / 128, 117.0 / 128):
        F = np.where(Xp > 0, 1.0, -N)
        up = np.where(F > 0, 2.0 ** -8, 2.0 ** -9)             # half gap toward +inf: 1 -> 2^-8; -N in (-1,-1/2) -> 2^-9
        G = F + 0.999 * up
        assert np.array_equal(rn_1_8_7(G).astype(np.float64), F)
        s = np.linalg.svd(G, compute_uv=False)
        sc = 2.0 ** -np.ceil(np.log2(s[0]))                     # power-of-two prescale (keeps rn exact, avoids overflow)
        nu = ladder(G * sc) / sc
        print(f"Part B  m={m} n={G.shape[1]} N={N}: sigma_1(G)={s[0]:.6f} sigma_2={s[1]:.6f} "
              f"sigma_1(rnG)={np.linalg.svd(F, compute_uv=False)[0]:.6f}  ratios j=0..4: "
              + " ".join(f"{s[0] / nu[j]:.5f}" for j in range(5)))
        for j in range(5):
            r = s[0] / nu[j]
            if r > best.get(j, (0,))[0]:
                best[j] = (r, N)
    for j in range(5):
        r, N = best[j]
        thr = max(infl(j), (1 + U) ** ((j + 1) / 2))
        print(f"   j={j}: max sigma_1/nu = {r:.6f} (N={N})   J2 inflation = {infl(j):.6f}  (1+u)^((j+1)/2) = "
              f"{(1 + U) ** ((j + 1) / 2):.6f}   {'J2 VIOLATED (both readings)' if r > thr else ''}")
        if j >= 1:
            ok2 &= r > thr
    print(f"J1 broken: {ok1}   J2 broken: {ok2}   ({time.time() - t0:.1f}s)")
    return 0 if (ok1 and ok2) else 1


if __name__ == "__main__":
    sys.exit(main())
