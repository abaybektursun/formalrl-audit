#!/usr/bin/env python3
"""BREAK H14 (both clauses): Gram accumulation  A_0 = mm(X_0,X_0^T);  A_{t+1} = q_t(A_t)^2 A_t,  W_{t+1} = q_t(A_t) W_t
on m x m matrices only;  Q = mm(W_T, X_0).
 clause 1: '||QQ^T - I||_2 <= 0.05 whenever kappa(X_0) <= 2^4, everything in the engine'               -> false
 clause 2: '... whenever kappa(X_0) <= 2^12 if the m x m work is exact binary32 (2 engine products)'  -> false
Variants:  E = every product in the (1,8,7)/binary32 engine;  F = m x m in binary32;  D = m x m in binary64
(D isolates the error of the single final contraction rn(W_T) rn(X_0)).  Chain: Newton-Schulz quintic
q(a) = (15 - 10 a + 3 a^2)/8 with ceil(log_1.875 kappa)+4 stages (stable at the top end, converged to < 1e-6
in exact arithmetic), X_0 normalised to sigma_max = 1.
Root cause: W_T ~ A^{-1/2} has norm kappa; entrywise rounding of W_T to 8 bits perturbs it by ~2^-8 kappa * c,
and ||dW A^{1/2}|| is NOT reduced by the conditioning: orthogonality error ~ 0.4..1.0 * kappa * 2^-8 (slope 1 in
kappa, independent of m) even with exact m x m arithmetic; in variant E the small eigenvalues kappa^-2 of A_t
drown in the 2^-8 operand rounding (error ~kappa^2, then divergence).   Exit 0 == statement broken."""
import os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, "/workspace/claude-work/verify")
from float_formats import rn_1_8_7, matmul_1_8_7_acc32

f32 = np.float32
mmE = matmul_1_8_7_acc32
mmF = lambda a, b: np.matmul(a.astype(f32), b.astype(f32), dtype=f32)
mmD = lambda a, b: np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)

def gram_polar(X0, kappa, mode):
    mm = {"E": mmE, "F": mmF, "D": mmD}[mode]; dt = np.float64 if mode == "D" else f32
    X0 = X0.astype(f32)
    A = mmE(X0, X0.T).astype(dt)                       # engine product no. 1
    m = A.shape[0]; I = np.eye(m, dtype=dt); W = I.copy()
    T = int(np.ceil(np.log(max(kappa, 1.0001)) / np.log(1.875))) + 4
    for t in range(T):
        q = (dt(1.875) * I + dt(-1.25) * A + dt(0.375) * mm(A, A)).astype(dt)
        W = mm(q, W); A = mm(q, mm(A, q))
        if not np.all(np.isfinite(A)): return np.inf
    Q = mmE(W.astype(f32), X0).astype(np.float64)       # engine product no. 2
    return np.linalg.norm(Q @ Q.T - np.eye(m), 2)

def orth(rng, n, k): return np.linalg.qr(rng.standard_normal((n, k)))[0]
def spec_matrix(rng, m, n, s): return (orth(rng, m, m) * np.asarray(s)) @ orth(rng, n, m).T
spectra = {"logspaced": lambda m, k: np.logspace(0, -np.log10(k), m),
           "half 1 / half 1/kappa": lambda m, k: np.r_[np.ones(m // 2), np.ones(m - m // 2) / k],
           "one small": lambda m, k: np.r_[np.ones(m - 1), 1.0 / k]}
fmt = lambda v: "  diverged" if not np.isfinite(v) or v > 1e3 else f"{v:10.4f}"

print("clause 1: kappa = 2^4 exactly, random singular vectors, n = 8m.   ||QQ^T - I||_2  (claim: <= 0.05)")
print("    m   spectrum                 E (all engine)   F (m x m binary32)   D (m x m binary64)")
c1 = []; c1D = []
for m in (32, 64, 128, 256):
    rng = np.random.default_rng(m)
    for sname, sf in spectra.items():
        G = spec_matrix(rng, m, 8 * m, sf(m, 16.0))
        e = [gram_polar(G, 16.0, v) for v in "EFD"]
        c1.append(e[0]); 
        if sname.startswith("half"): c1D.append(e[2])
        print(f"  {m:4d}   {sname:22s} {fmt(e[0])}       {fmt(e[1])}           {fmt(e[2])}")
# structured input that defeats even EXACT m x m work at kappa < 16: 2x2 blocks [[a,b],[b,a]], a = 130/256, b = 227/512,
# all entries exactly representable, sigma = a+-b, kappa = 14.76; W = A^{-1/2} has entries sitting on (1,8,7) rounding ties.
a, b = 130 / 256, 227 / 512; m = 64; Gt = np.zeros((m, 8 * m))
for i in range(m // 2):
    Gt[2 * i, 16 * i] = a; Gt[2 * i, 16 * i + 1] = b; Gt[2 * i + 1, 16 * i] = b; Gt[2 * i + 1, 16 * i + 1] = a
st = np.linalg.svd(Gt, compute_uv=False); et = [gram_polar(Gt, 16.0, v) for v in "EFD"]
print(f"    64   2x2 tie blocks, kappa={st[0]/st[-1]:.2f}, ||X0||_2={st[0]:.3f}:  E {fmt(et[0])}   F {fmt(et[1])}   D {fmt(et[2])}")

print("\nclause 2 and scaling in kappa (m = 64 and 128, logspaced spectrum):")
print("  kappa      E(m=64)    F(m=64)    D(m=64)  |    E(m=128)   F(m=128)   D(m=128)")
tab = {}
for lk in range(0, 13):
    row = f"  2^{lk:<3d}"
    for m in (64, 128):
        rng = np.random.default_rng(1000 * m + lk)
        G = spec_matrix(rng, m, 8 * m, spectra["logspaced"](m, 2.0 ** lk))
        for v in "EFD":
            tab[(m, lk, v)] = gram_polar(G, 2.0 ** lk, v); row += fmt(tab[(m, lk, v)]) + " "
        row += " | " if m == 64 else ""
    print(row)
def slope(m, v, lo, hi):
    ks = np.arange(lo, hi + 1); y = np.log2([tab[(m, k, v)] for k in ks]); return np.polyfit(ks, y, 1)[0]
sF = [slope(m, "F", 2, 9) for m in (64, 128)]; sD = [slope(m, "D", 2, 9) for m in (64, 128)]
sE1 = [slope(m, "E", 1, 3) for m in (64, 128)]; sE2 = [slope(m, "E", 3, 5) for m in (64, 128)]
print(f"fitted exponents d log(err)/d log(kappa):  F on 2^2..2^9: {sF[0]:.2f}, {sF[1]:.2f};  D: {sD[0]:.2f}, {sD[1]:.2f};  "
      f"E on 2^1..2^3: {sE1[0]:.2f}, {sE1[1]:.2f};  E on 2^3..2^5: {sE2[0]:.2f}, {sE2[1]:.2f} (then divergence)")
cF = np.mean([tab[(m, k, "F")] / (2.0 ** k * 2.0 ** -8) for m in (64, 128) for k in range(2, 10)])
print(f"F/D law: err ~ {cF:.2f} * kappa * 2^-8 (logspaced spectrum; ~1.0 * kappa * 2^-8 for the half/half spectrum)")
horizonF = max(k for k in range(13) if all(tab[(m, k, "F")] <= 0.05 for m in (64, 128)))
horizonE = max(k for k in range(13) if all(tab[(m, k, "E")] <= 0.05 for m in (64, 128)))
print(f"largest kappa with err <= 0.05 for the logspaced family:  E: 2^{horizonE}   F: 2^{horizonF}   (claimed 2^4 and 2^12)")
checks = [min(c1) > 0.05,                 # clause 1 fails for every spectrum and every m at kappa = 16
          min(c1D) > 0.05,                # half/half spectrum: even exact m x m work fails at kappa = 16 (final contraction alone)
          et[2] > 0.07,                   # tie blocks, kappa = 14.76, exact m x m work
          all(tab[(m, 8, "F")] > 0.15 for m in (64, 128)), all(tab[(m, 12, "F")] > 1.0 for m in (64, 128))]
print("asserted:", checks)
ok = all(checks)
print("H14 BROKEN (both clauses)" if ok else "H14 counterexamples did not reproduce")
sys.exit(0 if ok else 1)
