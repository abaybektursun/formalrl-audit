#!/usr/bin/env python3
"""BREAK H6: 'starting from X_0 = P_U G P_V (float64, ||X_0||_2 <= 1) and running 5 quintic stages in the
engine WITHOUT re-projection, ||U_k^T X_5||_2 and ||X_5 V_k||_2 stay <= 10 * 2^-8 = 0.0391'.
Mechanism: entrywise (1,8,7) rounding of X_t is NOT confined to range(P_U) x range(P_V); it creates new singular
triples of size ~2^-9..2^-8 * ||X||_F/sqrt(m) along U_k, and an odd polynomial multiplies a small singular value by
p'(0) = c1 every stage (prod c1 = 23 for Newton-Schulz, ~45 for a matched Remez chain, ~640 for the kappa=1e3 chain).
Shown for the two natural evaluation forms and four quintics:
  (1) Gaussian G, m x 8m, random U_k, V_k: 1-rectangular-product form 'B' exceeds the bound for every quintic.
  (2) Adversarial X_0 (entries just below rounding ties so that all rounding errors have the same sign, U_k = 1/sqrt(m)):
      ||U_k^T rn(X_0)|| is already 0.021 (m=64) / 0.044 (m=256) and Newton-Schulz in form 'B' ends at 0.44 / 0.76.
  (3) The Horner form 'H' (unrounded c1*X) keeps the residual ~1e-2 for NS / matched Remez on well-conditioned inputs
      (reported as the surviving regime) but also fails for an ill-conditioned (square) Gaussian with the matched Remez chain.
Exit 0 == statement broken."""

import os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, "/workspace/claude-work/verify")
from float_formats import rn_1_8_7, matmul_1_8_7_acc32

def remez_odd(rho, d, iters=60, ngrid=20001):
    """best odd polynomial of degree d (coefficients of x, x^3, ..) approximating 1 on [rho,1] -> (c, E, alternant)."""
    q = (d - 1) // 2; powers = np.arange(1, d + 1, 2)
    if rho > 0.999:   # converged regime: recentred Newton-Schulz polynomial (E < 1e-6)
        ns = {1: [1.5, -0.5], 2: [1.875, -1.25, 0.375], 3: [2.1875, -2.1875, 1.3125, -0.3125]}[q]
        mid = 0.5 * (1 + rho); c = np.array([ns[j] / mid ** (2 * j + 1) for j in range(q + 1)])
        xs = np.linspace(rho, 1, 2001); pv = (xs[:, None] ** powers[None, :]) @ c
        cen = 0.5 * (pv.max() + pv.min()); c = c / cen; pv = pv / cen
        return c, float(np.max(np.abs(pv - 1))), np.linspace(rho, 1, q + 2)
    k = np.arange(q + 2)
    ref = np.exp(np.log(rho) * (1 - 0.5 * (1 - np.cos(np.pi * k / (q + 1)))))
    grid = np.unique(np.concatenate([np.exp(np.linspace(np.log(rho), 0.0, ngrid)), np.linspace(rho, 1.0, ngrid)]))
    for it in range(iters):
        M = np.zeros((q + 2, q + 2)); M[:, :q + 1] = ref[:, None] ** powers[None, :]; M[:, q + 1] = (-1.0) ** k
        sol = np.linalg.solve(M, np.ones(q + 2)); c, h = sol[:q + 1], sol[q + 1]
        err = (grid[:, None] ** powers[None, :]) @ c - 1.0
        runs = np.split(np.arange(len(grid)), np.nonzero(np.diff(np.sign(err)) != 0)[0] + 1)
        cand = np.array([r[np.argmax(np.abs(err[r]))] for r in runs if len(r)])
        if len(cand) < q + 2: break
        best = max(((np.min(np.abs(err[cand[s:s + q + 2]])), s) for s in range(len(cand) - q - 1)))[1]
        sel = cand[best:best + q + 2]; newref = grid[sel].copy()
        e = lambda x: (np.asarray(x)[..., None] ** powers) @ c - 1.0
        for j in range(q + 2):
            if rho < newref[j] < 1.0:
                lo = grid[max(sel[j] - 1, 0)]; hi = grid[min(sel[j] + 1, len(grid) - 1)]
                for _ in range(60):
                    m1 = lo + (hi - lo) * 0.381966; m2 = lo + (hi - lo) * 0.618034
                    if abs(e(m1)) < abs(e(m2)): lo = m1
                    else: hi = m2
                newref[j] = 0.5 * (lo + hi)
        done = np.max(np.abs(newref - ref)) < 1e-15; ref = newref
        if done: break
    return c, abs(h), ref

def stage_engine(X, c, form):
    """X+ = c1 X + c3 A X + c5 A^2 X, A = X X^T, every matmul in the (1,8,7)/binary32 engine.
    form 'B': B = c1 I + c3 A + c5 mm(A,A);  X+ = mm(B, X)                 (1 rectangular product / stage)
    form 'H': Y = mm(A, X); X+ = c1 X + c3 Y + c5 mm(A, Y)  (c1 X never rounded; 2 rectangular products / stage)"""
    X = np.asarray(X, dtype=np.float32); c = [np.float32(v) for v in c]
    A = matmul_1_8_7_acc32(X, X.T)
    if form == "B":
        B = c[0] * np.eye(A.shape[0], dtype=np.float32) + c[1] * A; Ak = A
        for cj in c[2:]:
            Ak = matmul_1_8_7_acc32(Ak, A); B = B + cj * Ak
        return matmul_1_8_7_acc32(B.astype(np.float32), X)
    out = c[0] * X; Y = X
    for cj in c[1:]:
        Y = matmul_1_8_7_acc32(A, Y); out = out + cj * Y
    return out.astype(np.float32)

def stage_exact(X, c):
    A = X @ X.T; out = c[0] * X; Y = X
    for cj in c[1:]:
        Y = A @ Y; out = out + cj * Y
    return out

def orth(rng, n, k):
    return np.linalg.qr(rng.standard_normal((n, k)))[0] if k else np.zeros((n, 0))

def spec_matrix(rng, m, n, s):
    return (orth(rng, m, m) * np.asarray(s)) @ orth(rng, n, m).T

def chain_margin(rho0, T, eta_top, eta_low, d=5):
    """greedy Remez chain with relative safety margins: stage output assumed in [min p (1-eta_low), max p (1+eta_top)],
    each stage normalised so the certified upper end is exactly 1.  eta = 0 gives the textbook greedy chain."""
    out = []; rho = rho0
    for t in range(T):
        c, E, ref = remez_odd(rho, d)
        out.append(c / ((1 + E) * (1 + eta_top)))
        rho = (1 - E) * (1 - eta_low) / ((1 + E) * (1 + eta_top))
    return out, rho

THR = 10 * 2.0 ** -8
NS = [np.array([1.875, -1.25, 0.375])] * 5
TUNED = [np.array([3.4445, -4.7750, 2.0315])] * 5            # widely used "tuned" quintic with p'(0) = 3.44

def residuals(X0, U, V, chain, form):
    X = X0.astype(np.float32)
    for c in chain: X = stage_engine(X, c, form)
    X = X.astype(np.float64)
    return np.linalg.norm(U.T @ X, 2), np.linalg.norm(X @ V, 2)

def projected_gaussian(rng, m, n, k):
    G = rng.standard_normal((m, n)); U = orth(rng, m, k); V = orth(rng, n, k)
    X0 = (np.eye(m) - U @ U.T) @ G @ (np.eye(n) - V @ V.T)
    s = np.linalg.svd(X0, compute_uv=False)
    return X0 / (1.001 * s[0]), U, V, s[m - k - 1] / s[0]

def coherent(m, n, seed=0):
    """X with zero column sums whose entries sit just inside rounding cells so that EVERY entry rounds by -(0.5-1/m) ulp."""
    rng = np.random.default_rng(seed); p = m // 2; eps = 1.0 / m
    S = np.ones((m, n))
    for j in range(n): S[rng.permutation(m)[:p], j] = -1
    X = np.where(S > 0, 1 + (0.5 - eps) / 128, -(1 + (0.5 + eps) / 128))
    for j in range(n): X[np.nonzero(S[:, j] > 0)[0][-1], j] = 1 + (1.5 - eps) / 128
    G = X * 2.0 ** -int(np.ceil(np.log2(np.linalg.norm(X, 2))))          # power-of-two scaling keeps the mantissas
    U = np.ones((m, 1)) / np.sqrt(m)
    X0 = (np.eye(m) - U @ U.T) @ G                                         # = G up to 1e-16
    V = np.linalg.svd(X0, full_matrices=True)[2][-1:, :].T                 # a null vector of X0
    X0 = X0 @ (np.eye(n) - V @ V.T)
    s = np.linalg.svd(X0, compute_uv=False)
    return X0, U, V, s[m - 2] / s[0], np.abs(X0 - G).max()

results = {}
print(f"bound under test: 10*2^-8 = {THR:.4f};  entries are  ||U_k^T X_5||_2 / ||X_5 V_k||_2\n")
rng = np.random.default_rng(0)
cases = []
for (m, n, k) in [(64, 512, 4), (128, 1024, 8), (16, 2048, 2), (64, 64, 4)]:
    X0, U, V, rho = projected_gaussian(rng, m, n, k); cases.append((f"Gaussian m={m} n={n} k={k}", X0, U, V, rho))
for (m, n) in [(64, 512), (256, 2048)]:
    X0, U, V, rho, dev = coherent(m, n)
    r0 = np.linalg.norm(U.T @ rn_1_8_7(X0).astype(np.float64), 2)
    cases.append((f"tie-coherent m={m} n={n} k=1 (||X0||_2={np.linalg.norm(X0,2):.3f}, ||U^T rn(X0)||={r0:.4f})", X0, U, V, rho))
for name, X0, U, V, rho in cases:
    chains = {"Newton-Schulz": NS, "Remez(matched)": chain_margin(0.95 * rho, 5, 0.0, 0.0)[0],
              "Remez(kappa=1e3)": chain_margin(1e-3, 5, 0.0, 0.0)[0], "tuned(3.44,-4.78,2.03)": TUNED}
    print(f"{name}   [rho+ = sigma_min+/sigma_max = {rho:.3f}; exact-arithmetic residual of X_0: {np.linalg.norm(U.T@X0,2):.1e}]")
    for cname, ch in chains.items():
        rB = residuals(X0, U, V, ch, "B"); rH = residuals(X0, U, V, ch, "H")
        results[(name.split(" (")[0], cname)] = (rB, rH)
        print(f"     {cname:24s} form B: {rB[0]:8.4f} / {rB[1]:8.4f}  {'VIOLATED' if max(rB) > THR else 'ok      '}   form H: {rH[0]:8.4f} / {rH[1]:8.4f}  {'VIOLATED' if max(rH) > THR else 'ok'}")
key = lambda a, b: results[(a, b)]
checks = [max(key("tie-coherent m=64 n=512 k=1", "Newton-Schulz")[0]) > 5 * THR,
          max(key("tie-coherent m=256 n=2048 k=1", "Newton-Schulz")[0]) > 10 * THR,
          max(key("Gaussian m=64 n=512 k=4", "Remez(matched)")[0]) > THR,
          max(key("Gaussian m=64 n=512 k=4", "Remez(kappa=1e3)")[0]) > 10 * THR,
          max(key("Gaussian m=64 n=512 k=4", "Remez(kappa=1e3)")[1]) > 5 * THR,
          max(key("Gaussian m=64 n=64 k=4", "Remez(matched)")[1]) > THR]
print("\nasserted violations:", checks)
ok = all(checks)
print("H6 BROKEN" if ok else "H6 counterexamples did not reproduce")
sys.exit(0 if ok else 1)
