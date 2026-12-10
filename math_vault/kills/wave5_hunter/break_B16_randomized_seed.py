"""B16 (impl/b16_aposteriori_polar_certificates.py), wave 5: eps_randomized is claimed "PROVEN except with probability
delta = 1e-12 over this module's own probes", but the probes are FIXED (default_rng(seed = 0)).  An input whose bad left
singular direction is orthogonal to the 12 probe vectors gets eps_randomized = 0.22-0.28 while max|sigma_i(Q) - 1| = 0.87-0.98,
deterministically.  (eps_rigorous correctly returns None / 0.94 here; certified_randomized stays False because the
cube-root HMT bound cannot reach 2^-8 through (1,8,7) leakage -- so this breaks the probability statement, not 'certified'.)
Secondary (inherited from impl/b1 frobenius_upper/power_lower, binary32 squares): scale-invariant inputs crash --
ValueError('rho0 must be > 0') for ||G|| >~ 1e18 or <~ 1e-19, ZeroDivisionError at 1e-30.
Status at 05:5x: fixed upstream (randomized=True is opt-in, seed=None = fresh entropy by default; inputs pre-scaled by
an exact power of 2) -> this script now exercises the production setting and should print NOT reproduced.
Exit 0 = BROKEN (eps_randomized below the actual error in some case)."""
import os
import sys
import warnings

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = ["/workspace/claude-work/impl"]
import numpy as np  # noqa: E402

import b16_aposteriori_polar_certificates as B16  # noqa: E402


def seed_aware(m, n, sbad, orth=True):
    rng = np.random.default_rng(1)
    U = np.linalg.qr(rng.standard_normal((m, m)))[0]
    if orth:
        Qy = np.linalg.qr(np.random.default_rng(0).standard_normal((m, B16.PROBES)))[0]   # the module's probes
        w = U[:, -1] - Qy @ (Qy.T @ U[:, -1])
        U = np.roll(np.linalg.qr(np.column_stack([w / np.linalg.norm(w), rng.standard_normal((m, m - 1))]))[0], -1, 1)
    V = np.linalg.qr(rng.standard_normal((n, m)))[0]
    s = np.geomspace(1, 0.05, m)
    s[-1] = sbad
    return (U * s) @ V.T


if __name__ == "__main__":
    bad = 0
    for m, n, sbad, orth in ((256, 512, 1e-6, False), (256, 512, 1e-6, True), (200, 333, 1e-4, True),
                             (128, 128, 1e-5, True)):
        # randomized became opt-in with fresh OS entropy (seed=None) after this kill; probe the production setting.
        # (seed=0 still reproduces the attack, now documented as test-only.)
        Q, info = B16.polar_187_certified(seed_aware(m, n, sbad, orth), kappa=100.0, randomized=True)
        a = float(np.max(np.abs(np.linalg.svd(Q.astype(np.float64), compute_uv=False) - 1)))
        wrong = a > info["eps_randomized"]
        bad += wrong
        print("%dx%d sigma_min=%g probe-orthogonal=%s: actual %.3f | eps_randomized %.3f (delta %g) | eps_rigorous %s %s" % (
            m, n, sbad, orth, a, info["eps_randomized"], info["delta"], info["eps_rigorous"],
            "<- RANDOMIZED BOUND WRONG" if wrong else ""))
    warnings.simplefilter("ignore")
    G = np.random.default_rng(0).standard_normal((64, 128))
    for sc in (1e-30, 1e-19, 1e18):
        try:
            B16.polar_187_certified(G * sc, kappa=100.0)
            print("scale %g: ok" % sc)
        except Exception as ex:   # noqa: BLE001
            print("scale %g: crash %r (scale-invariant problem)" % (sc, ex))
    print("BROKEN" if bad else "NOT reproduced")
    sys.exit(0 if bad else 1)
