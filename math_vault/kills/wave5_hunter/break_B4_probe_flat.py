"""B4/B10/B12 warm-path complement probe (impl/subspace_probe.py, THM-B4 "Warm-path complement probe"), wave 5:
FALSE CERTIFICATES survive the probe, (i) for random hidden directions when the complement has a wide flat cluster just
below tau (rho_perp -> 1, where the stated miss bound is vacuous), and (ii) deterministically when the hidden direction is
orthogonal to the probe's FIXED Gaussian start block (default_rng(seed + attempt + 7919), seed = 0 by default) -- there the
stated bound evaluates to 7e-4 but the miss happens with certainty.

G_old (700 x 1031, rank 200, binary32): s = [1, .46, .22, .1 | shoulder linspace(.09, .085) x20 | geometric tail to 1e-4].
Previous state: info = topk_subspace(G_old, 4) (certified).  Update (documented usage, warm block = info["V_block"]):
  G_new = G_old + alpha theta_k u_1 v_1^T + sum_{j=2..J} beta tau u_j v_j^T,   u_j in null(G_old^T), v_j in null(G_old)
(tau = (theta_k + theta_l)/2 = 0.928 theta_k).  The new top-4 contains v_1 (new gap s_5/s_4 = 1/alpha = 0.95-0.98); the
warm block is an exact invariant pair, so est ~ 7e-7 and only the probe can object.  sin-theta vs a binary64 SVD oracle.
Exit 0 = BROKEN (some entry point returns certified=True with sin-theta > 1e-6)."""
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = ["/workspace/claude-work/impl"]
import numpy as np  # noqa: E402

import b4_svdfree_subspace_tracking as B4  # noqa: E402
import b10_chebyshev_subspace_tracking as B10  # noqa: E402
import b12_adaptive_slice_tracking as B12  # noqa: E402
import subspace_probe as P  # noqa: E402

ENTRY = dict(b4=(B4.topk_subspace, P.update_subspace_probed), b10=(B10.topk_subspace_cheb, B10.update_subspace_cheb),
             b12=(B12.topk_subspace_adaptive, B12.update_subspace_adaptive))
K = 4


def base(m=700, n=1031, R=200, W=20, seed=11):
    rng = np.random.default_rng(seed)
    top = 10.0 ** (-np.arange(K) / (K - 1))
    sh = np.linspace(0.9, 0.85, W) * top[-1]
    tail = sh[-1] * 0.98 * (1e-4 / (sh[-1] * 0.98)) ** (np.arange(R - K - W) / (R - K - W - 1))
    s = np.concatenate([top, sh, tail])
    Q = np.linalg.qr(rng.standard_normal((m, m)))[0]
    Z = np.linalg.qr(rng.standard_normal((n, n)))[0]
    G = ((Q[:, :R] * s) @ Z[:, :R].T).astype(np.float32)
    Uf, sv, Vt = np.linalg.svd(G.astype(np.float64), full_matrices=True)
    r = int(np.sum(sv > sv[0] * 1e-6))
    return G, Uf[:, r:], Vt[r:].T


def update(G, info, UL, VR, alpha, beta, J, vseed, orth_omega=False):
    sig = info["sigma"].astype(np.float64)
    tk, tau = sig[K - 1], 0.5 * (sig[K - 1] + sig[-1])
    rng = np.random.default_rng(vseed)
    Uj = UL @ np.linalg.qr(rng.standard_normal((UL.shape[1], J)))[0]
    Cc = rng.standard_normal((VR.shape[1], J))
    if orth_omega:                                  # v_1 orthogonal to the probe's fixed start blocks (attempts 0..2)
        Om = np.concatenate([np.random.default_rng(a + 7919).standard_normal((G.shape[1], P.R_PROBE))
                             for a in range(P.MAX_RETRY + 1)], axis=1)
        Qc = np.linalg.qr(VR.T @ Om)[0]
        Cc[:, 0] -= Qc @ (Qc.T @ Cc[:, 0])
    Vj = VR @ np.linalg.qr(Cc)[0]
    s = np.full(J, beta * tau)
    s[0] = alpha * tk
    return (G.astype(np.float64) + (Uj * s) @ Vj.T).astype(np.float32)


def sin_theta(G1, U, V):
    Uo, so, Vto = np.linalg.svd(G1.astype(np.float64), full_matrices=False)
    f = lambda E, X: float(np.linalg.norm(X.astype(np.float64) - E @ (E.T @ X.astype(np.float64)), 2))
    return max(f(Uo[:, :K], U), f(Vto[:K].T, V))


if __name__ == "__main__":
    G, UL, VR = base()
    total = 0
    for name, (cold, upd) in ENTRY.items():
        info = cold(G, K)[3]
        print("%s cold: certified=%s est=%.1e theta_k=%.4f theta_l=%.4f" % (name, info["certified"], info["est"],
                                                                         info["sigma"][K - 1], info["sigma"][-1]))
        cases = [(1.02, 0.95, 450, sd, False) for sd in range(3)] + [(1.05, 0.95, 450, sd, False) for sd in range(3)]
        if name == "b4":
            cases.append((1.5, 0.95, 450, 0, True))
        for alpha, beta, J, sd, orth in cases:
            G1 = update(G, info, UL, VR, alpha, beta, J, 3000 + sd, orth)
            U, V, s, i1 = upd(G1, info["U_block"], info["V_block"], K)
            e = sin_theta(G1, U, V)
            bad = bool(i1["certified"] and e > 1e-6)
            total += bad
            print("  %s alpha=%.2f beta=%.2f J=%d %s: certified=%s est=%.1e sin-theta=%.2e probe(mu/tau)=%s %s" % (
                name, alpha, beta, J, "v perp fixed Omega" if orth else "random v_%d" % sd, i1["certified"], i1["est"],
                e, ["%.3f" % (mu / tau) for mu, tau, _ in i1["probe"]], "FALSE CERTIFICATE" if bad else ""), flush=True)
    print("BROKEN (%d false certificates)" % total if total else "NOT reproduced")
    sys.exit(0 if total else 1)
