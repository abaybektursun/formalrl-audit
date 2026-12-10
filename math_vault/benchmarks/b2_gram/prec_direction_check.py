"""What is certified: orthogonality of the output vs distance to Polar(X0) (conditioning-limited)."""
import sys, math
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), "verify"))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import b2_prec as B, b2_steer as S
INF = float("inf")
def polar(X):
    U_, s, Vt = np.linalg.svd(np.asarray(X, np.float64), full_matrices=False); return U_ @ Vt
m, n = 64, 512
print("kappa  plan     orth-err     ||Q-Polar(rn X0)||  ||Q-Polar(X0)||   ||Polar(rnX0)-Polar(X0)||   u*kappa")
for kappa in (16, 64, 256):
    rng = np.random.default_rng(int(kappa))
    X0 = B.spec_matrix(rng, m, n, B.SPECTRA["logspaced"](m, kappa)) / (1 + 2 * B.U)
    Xt = B.rn_1_8_7(X0.astype(np.float32)); sv = np.linalg.svd(Xt.astype(np.float64), compute_uv=False)
    P0, Pt = polar(X0), polar(Xt)
    for name, plan in (("PCC", [(INF, "plain"), (INF, "centred"), (INF, "centred")]),
                       ("s64-CC", [(64.0, "centred"), (INF, "centred"), (INF, "centred")])):
        Q, infos, eps, d = S.run_scheme(Xt, sv[-1] * (1 - 1e-6), sv[0] * (1 + 1e-6), plan)
        if Q is None: continue
        Qd = Q.astype(np.float64)
        print(f"{kappa:<6d} {name:8s} {B.orth_err(Q):9.2e}   {np.linalg.norm(Qd-Pt,2):12.2e}   {np.linalg.norm(Qd-P0,2):12.2e}"
              f"   {np.linalg.norm(Pt-P0,2):12.2e}            {B.U*kappa:8.2e}")
