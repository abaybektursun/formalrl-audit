"""Decompose the single-segment Ozaki floor: Gram accumulation (binary32 vs exact) x m-by-m work (F vs D)."""
import math, sys
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), "verify"))
import numpy as np
import b2_prec as B
m, n = 64, 256
print("kappa  spectrum    G1-ozaki: [Gram b32, mxm F] [Gram b32, mxm D] [Gram exact, mxm D]   eta_A=||A^-1/2 F_A A^-1/2||  plain(D,exactGram)/(u k)")
for lk in range(3, 13):
    k = 2.0 ** lk
    for sp in ("logspaced", "half/half"):
        rng = np.random.default_rng(100 * lk + len(sp))
        X0 = B.spec_matrix(rng, m, n, B.SPECTRA[sp](m, k)) / (1 + 2 * B.U)
        Xt = B.rn_1_8_7(X0.astype(np.float32))
        Xd = Xt.astype(np.float64)
        Aex = Xd @ Xd.T                      # exact (products exact, n=256 sums exact in binary64 to ~1e-16 rel)
        A32 = B.mmE(Xt, Xt.T).astype(np.float64)
        lam, V = np.linalg.eigh(Aex)
        Ais = (V / np.sqrt(lam)) @ V.T
        etaA = np.linalg.norm(Ais @ (A32 - Aex) @ Ais, 2)
        out = []
        for Asrc, mode in ((A32, "F"), (A32, "D"), (Aex, "D")):
            lam2, V2 = np.linalg.eigh(Asrc)
            if lam2.min() <= 0:
                out.append(float("inf")); continue
            W = (V2 / np.sqrt(lam2)) @ V2.T
            if mode == "F":    # binary32 m x m surrogate: W rounded to binary32 (exact inverse sqrt otherwise)
                W = W.astype(np.float32)
            out.append(B.orth_err(B.contract(W.astype(np.float32), Xt, "ozaki")))
        lamE, VE = np.linalg.eigh(Aex); WE = (VE / np.sqrt(lamE)) @ VE.T
        pl = B.orth_err(B.contract(WE.astype(np.float32), Xt, "plain")) / (B.U * k)
        print(f"2^{lk:<3d} {sp:10s}  {out[0]:12.3e} {out[1]:12.3e} {out[2]:12.3e}     {etaA:10.3e}   {pl:6.3f}")
