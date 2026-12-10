"""Spot check at the table's smallest size (m=256, n=1024) + noise-free-designed rectangular chain horizon."""
import math, sys, time
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), "verify"))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import b2_prec as B
m, n = int(sys.argv[1]), int(sys.argv[2])
f = 0.5 * B.U32 * math.sqrt(n)
t0 = time.time()
for lk in (4, 8, 10, 12, 14):
    rng = np.random.default_rng(lk)
    X0 = B.spec_matrix(rng, m, n, B.SPECTRA["logspaced"](m, 2.0 ** lk)) / (1 + 2 * B.U)
    Xt = B.rn_1_8_7(X0.astype(np.float32))
    s = np.linalg.svd(Xt.astype(np.float64), compute_uv=False); rho0 = 0.98 * s[-1] / max(s[0], 1.0)
    line = f"2^{lk:<3d}"
    for S, how in ((1, "ozaki_centred"), (2, "centred"), (2, "ozaki_centred"), (3, "centred")):
        segs, eps = B.design_tikhonov(rho0, S, om_W=1.0, f_gram=f, how_last=how)
        Q = B.run_tikhonov(Xt, segs, how_last=how)
        line += f"  T{S}-{how[:3]} {B.orth_err(Q) if np.all(np.isfinite(Q)) else np.inf:9.2e}"
    # rectangular chain, noise-free greedy design from 0.9 rho0, centred (S_R-like) contraction per stage
    segs, eps = B.design_schedule(0.9 * rho0, 16, how="centred", c_W=0.0, om_X=0.0, K=1, eps_chain=1e-6)
    # truncate after convergence
    T = next((i + 1 for i, sg in enumerate(segs) if sg["ratio"] > 1 - 1e-6), len(segs))
    segs2, _ = B.design_schedule(0.9 * rho0, T, how="centred", c_W=0.0, om_X=0.0, K=1)
    Q = B.run_schedule(Xt, segs2, how="centred")
    line += f"  RC(T={T}) {B.orth_err(Q) if np.all(np.isfinite(Q)) else np.inf:9.2e}"
    print(line, flush=True)
print(f"({time.time()-t0:.1f}s)")
